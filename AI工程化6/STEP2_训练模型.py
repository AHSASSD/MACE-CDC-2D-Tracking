"""AI6 random initialization, focal loss, effective batch 32, complete epoch resume."""
import argparse
import json
import random
import time
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from common import *
from server_runtime import dataset as runtime_dataset,loader as runtime_loader,DevicePrefetch

def atomic_torch(path,obj):
    temp=path.with_suffix('.tmp');torch.save(obj,temp);temp.replace(path)

def graph_balanced_loss(logits,data):
    # Preserve the former batch=1 objective: each event has equal weight,
    # even when candidate edge counts differ or the last batch is smaller.
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),data.y,reduction='none')
    values=.5*(1-torch.exp(-bce)).square()*bce
    group=data.batch[data.edge_index[0]]
    shared=getattr(data,'shared_only',None)
    if shared is None:
        sums=values.new_zeros(data.num_graphs).index_add(0,group,values)
        count=torch.bincount(group,minlength=data.num_graphs).clamp_min(1)
    else:
        weight=1+3*shared.float()
        sums=values.new_zeros(data.num_graphs).index_add(0,group,values*weight)
        count=values.new_zeros(data.num_graphs).index_add(0,group,weight).clamp_min(1)
    return (sums/count).mean()

@torch.no_grad()
def evaluate(model,loader,device,amp,without_d=False):
    model.eval();loss_sum=edges=loss_weight=0;counts=np.zeros((3,3),np.int64)
    criterion=FocalLoss()
    shared_counts=None
    for g in loader:
        g=g.to(device,non_blocking=True)
        with torch.autocast(device_type=device.type,enabled=amp): logits=forward_edge_logits(model,g,without_d)
        edges+=len(g.y)
        if hasattr(g,'shared_only'):
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),g.y,reduction='none')
            weight=1+3*g.shared_only.float()
            loss_sum+=float((.5*(1-torch.exp(-bce)).square()*bce*weight).sum())
            loss_weight+=float(weight.sum())
        else:
            loss_sum+=criterion(logits,g.y).item()*len(g.y)
            loss_weight+=len(g.y)
        pred=logits.sigmoid()>=.5;target=g.y.bool()
        if hasattr(g,'shared_only'):
            if shared_counts is None:shared_counts=np.zeros(3,np.int64)
            shared_counts += [int(g.shared_only.sum()),int((pred&g.shared_only).sum()),int((pred&target&~g.shared_only).sum())]
        for k in range(3):
            mask=g.edge_kind==k
            counts[k]+=[int((pred&target&mask).sum()),int((pred&~target&mask).sum()),int((~pred&target&mask).sum())]
    types={k:{'precision':int(tp)/max(int(tp+fp),1),'recall':int(tp)/max(int(tp+fn),1),'f1':2*int(tp)/max(int(2*tp+fp+fn),1)} for k,(tp,fp,fn) in zip(['AA','AS','SS'],counts)}
    result={'loss':loss_sum/max(loss_weight,1),'edges':edges,'types':types,'macro_f1':sum(t['f1'] for t in types.values())/3}
    if shared_counts is not None:
        total,tp,ordinary=map(int,shared_counts)
        result['shared_only']={'true_edges':total,'true_positive':tp,'recall':tp/max(total,1),'ordinary_true_positive':ordinary}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-root',type=Path,default=DATA_ROOT);p.add_argument('--run-tag',default='joint_no_time_scratch_v1');p.add_argument('--epochs',type=int,default=200);p.add_argument('--resume',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--chunk-size',type=int,default=4096)
    p.add_argument('--without-d',action='store_true',help='Mask both drift observation features in training and validation')
    p.add_argument('--deadtime-overlay',type=Path)
    p.add_argument('--shared-with-d',action='store_true',
                   help='Fine-tune the drift-aware backbone with dead-time compatible labels')
    p.add_argument('--initialize-from',type=Path,help='Initialize weights only from a trusted AI6 training state')
    p.add_argument('--initial-with-d-weights',type=Path,help='Warm-start from an AI6 joint drift-aware weight file')
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--shared-geometry-v2',action='store_true',help='Train the geometry-context model from scratch')
    p.add_argument('--shared-loss-comparison',choices=['control','balanced'],
                   help='Warm-start the original backbone and vary only the loss')
    args=p.parse_args()
    if args.initial_with_d_weights and (args.without_d or args.initialize_from or args.shared_geometry_v2):
        p.error('--initial-with-d-weights requires the original joint architecture with drift features')
    if args.learning_rate is not None and (not np.isfinite(args.learning_rate) or args.learning_rate<=0):
        p.error('--learning-rate must be finite and positive')
    if args.shared_with_d and (args.without_d or not args.deadtime_overlay or not args.initialize_from):
        p.error('--shared-with-d requires an overlay and drift-aware initial weights')
    if args.shared_geometry_v2:
        if not args.without_d or not args.deadtime_overlay or args.initialize_from:
            p.error('--shared-geometry-v2 requires --without-d and --deadtime-overlay and starts from scratch')
    if args.shared_loss_comparison and (
            args.shared_geometry_v2 or not args.without_d or not args.deadtime_overlay or not args.initialize_from):
        p.error('--shared-loss-comparison requires the original geometry-only backbone, overlay and initial weights')
    compare_edges=bool(args.shared_geometry_v2 or args.shared_loss_comparison or args.shared_with_d)
    if compare_edges:
        import shared_geometry_v2 as shared_v2
    import os
    batch_size=int(os.getenv('MACE_BATCH_SIZE','1'));val_batch=int(os.getenv('MACE_VAL_BATCH_SIZE','1'))
    if batch_size not in [1,2,4,8,16,32] or val_batch<1:raise ValueError('Batch must divide effective batch32')
    accumulation=32//batch_size
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','2')));random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    device=torch.device(args.device);amp=device.type=='cuda'
    train=runtime_dataset(args.dataset_root,'train');val=runtime_dataset(args.dataset_root,'validation')
    if args.deadtime_overlay:
        if not (args.without_d or args.shared_with_d):
            p.error('Choose --without-d or --shared-with-d with the dead-time overlay')
        from deadtime_graph import DeadtimeGraphDataset
        train=DeadtimeGraphDataset(train,args.deadtime_overlay,args.dataset_root,compare_edges)
        val=DeadtimeGraphDataset(val,args.deadtime_overlay,args.dataset_root,compare_edges)
    if args.smoke:
        train=torch.utils.data.Subset(train,range(2));val=torch.utils.data.Subset(val,range(2))
    out=MODEL_ROOT/args.run_tag
    if out.exists() and not args.resume: raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=bool(args.resume))
    config={'profile':'AI6-joint-no-time-v1','hidden':256,'n_passes':8,'node_features':NODE_FEATURES,'edge_features':EDGE_FEATURES,'batch_size':1,'accumulation_steps':32,'amp':amp,'seed':SEED,'initial_lr':.001,'loss':'FocalLoss alpha=.5 gamma=2','weight_decay':.0001,'scheduler':'ReduceLROnPlateau val loss patience=10 factor=.5 min_lr=1e-6','dataset_metadata_sha256':sha(args.dataset_root/'dataset_metadata_joint_no_time.json'),'train_events':len(train),'validation_events':len(val),'smoke':args.smoke,'chunk_size':args.chunk_size}
    config['batch_size']=batch_size;config['accumulation_steps']=accumulation
    if args.without_d:
        config['masked_features']={'node':['d/10'],'edge':['delta_d/10']}
    if args.deadtime_overlay:
        config.update(deadtime_overlay_sha256=sha(args.deadtime_overlay))
        if not args.shared_geometry_v2:
            config['shared_positive_weight']=4
    if args.initialize_from:
        config['initial_weights_sha256']=sha(args.initialize_from)
    if args.initial_with_d_weights:
        config['initial_with_d_weights_sha256']=sha(args.initial_with_d_weights)
    model_type=JointInteractionNetwork
    loss_fn=graph_balanced_loss
    if args.shared_geometry_v2:
        model_type=shared_v2.SharedGeometryNetwork
        loss_fn=shared_v2.balanced_loss
        config.update(profile=shared_v2.PROFILE, implementation_sha256=sha(Path(shared_v2.__file__)),
                      derived_edge_slot_7='fraction_common_z_with_wire_gap_le_20mm',
                      node_context='log-count of axial/stereo neighbors within 15mm and 30mm',
                      loss='event-normalized focal plus separate shared-positive and near-hard-negative means',
                      shared_aux=shared_v2.SHARED_AUX, hard_negative_aux=shared_v2.HARD_NEGATIVE_AUX)
    if args.shared_loss_comparison:
        config.update(profile='shared_loss_comparison_v1', loss_arm=args.shared_loss_comparison,
                      implementation_sha256=sha(Path(shared_v2.__file__)))
        if args.shared_loss_comparison=='balanced':
            loss_fn=shared_v2.balanced_loss
            config.pop('shared_positive_weight',None)
            config.update(loss='event-normalized focal plus separate shared-positive and near-hard-negative means',
                          shared_aux=shared_v2.SHARED_AUX, hard_negative_aux=shared_v2.HARD_NEGATIVE_AUX)
    if args.shared_with_d:
        loss_fn=shared_v2.balanced_loss
        config.pop('shared_positive_weight',None)
        config.update(profile='shared_with_d_v1', initial_lr=.0003,
                      implementation_sha256=sha(Path(shared_v2.__file__)),
                      loss='event-normalized focal plus shared-positive and near-hard-negative means',
                      shared_aux=shared_v2.SHARED_AUX, hard_negative_aux=shared_v2.HARD_NEGATIVE_AUX,
                      selection=dict(precision=.90, max_total_recall_drop=.01,
                                     criterion='maximize shared recall above the baseline-relative total recall floor'))
    if compare_edges and not args.shared_with_d:
        config['selection']=dict(precision=.90,total_recall_floor=shared_v2.TOTAL_RECALL_FLOOR,
                                 criterion='maximize shared recall after total recall floor')
    if args.learning_rate is not None:
        config['initial_lr']=args.learning_rate
    model=model_type(chunk_size=args.chunk_size,recompute_policy=os.getenv('MACE_RECOMPUTE','all')).to(device)
    if args.initial_with_d_weights and not args.resume:
        model.load_state_dict(torch.load(args.initial_with_d_weights,map_location='cpu',weights_only=True))
    if args.initialize_from and not args.resume:
        source=torch.load(args.initialize_from,map_location='cpu',weights_only=args.shared_with_d)
        if args.shared_with_d:
            model.load_state_dict(source)
            print('INITIALIZED_FROM_DRIFT_AWARE_WEIGHTS',args.initialize_from,flush=True)
        else:
            if source['config'].get('masked_features') != config.get('masked_features'):
                raise ValueError('Initial weights use a different feature mask')
            model.load_state_dict(source['model'])
            print('INITIALIZED_WEIGHTS_FROM_EPOCH',source['epoch'],flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['initial_lr'],weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=10,factor=.5,min_lr=1e-6)
    scaler=torch.amp.GradScaler(device.type,enabled=amp);generator=torch.Generator().manual_seed(SEED)
    criterion=FocalLoss();start_epoch=1;best=float('inf');history=[]
    if args.resume:
        state=torch.load(args.resume,map_location=device,weights_only=False)
        if state['config']!=config: raise ValueError('Resume configuration mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        start_epoch=state['epoch']+1;best=state['best_validation_loss'];history=state['history']
        torch.set_rng_state(state['torch_rng'].cpu());generator.set_state(state['loader_rng'].cpu());random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        if amp:torch.cuda.set_rng_state_all([r.cpu() for r in state['cuda_rng']])
    save_json(out/'model_metadata_joint_no_time.json',config)
    train_loader=runtime_loader(train,batch_size,shuffle=True,generator=generator)
    val_loader=runtime_loader(val,val_batch)
    save_json(out/'server_runtime.json',{'cache':os.getenv('MACE_GRAPH_CACHE'),'workers':int(os.getenv('MACE_WORKERS','0')),'prefetch_factor':2,'pin_memory':os.getenv('MACE_PIN_MEMORY','0'),'async_transfer':os.getenv('MACE_ASYNC_TRANSFER','0'),'recompute_policy':model.recompute_policy,'slurm_job':os.getenv('SLURM_JOB_ID'),'slurm_step':os.getenv('SLURM_STEP_ID')})
    if args.shared_with_d:
        reference_path=out/'initial_validation.json'
        if args.resume:
            reference=json.loads(reference_path.read_text(encoding='utf-8'))
        else:
            print('VALIDATING_FROZEN_DRIFT_AWARE_BASELINE',flush=True)
            reference=shared_v2.evaluate_geometry(model,DevicePrefetch(val_loader,device),device,amp,
                                                   loss_fn,without_d=False)
            save_json(reference_path,reference)
        point=reference['all']['at_precision90']
        recall_floor=max(0.,point['total_recall']-.01) if point else 0.
    if not args.resume:
        atomic_torch(out/'training_state_joint_no_time.pth',{'config':config,'epoch':0,'best_validation_loss':best,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if amp else [],'loader_rng':generator.get_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state()})
    print('START',json.dumps(config,ensure_ascii=False),flush=True)
    try:
        for epoch in range(start_epoch,args.epochs+1):
            model.train();optimizer.zero_grad(set_to_none=True);total=edges=0;begin=time.perf_counter()
            for index,g in enumerate(DevicePrefetch(train_loader,device)):
                event_start=index*batch_size;group_start=(event_start//32)*32;group_size=min(32,len(train)-group_start)
                with torch.autocast(device_type=device.type,enabled=amp): logits=forward_edge_logits(model,g,args.without_d)
                loss=loss_fn(logits,g)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                scaler.scale(loss*g.num_graphs/group_size).backward()
                if (index+1)%accumulation==0 or index+1==len(train_loader):
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                total+=loss.item()*len(g.y);edges+=len(g.y)
                if index==0 or (index+1)%max(1,100//batch_size)==0:
                    event=min((index+1)*batch_size,len(train))
                    save_json(out/'training_progress.json',{'status':'training','epoch':epoch,'target_epochs':args.epochs,'event':event,'train_events':len(train),'batch_size':batch_size,'accumulation_steps':accumulation,'train_loss':total/max(edges,1),'elapsed_seconds':time.perf_counter()-begin,'updated_unix':time.time()})
                    print(f'epoch={epoch}/{args.epochs} event={event}/{len(train)} loss={total/max(edges,1):.6f}',flush=True)
                del logits,loss,g
            prefetched=DevicePrefetch(val_loader,device)
            if compare_edges:
                validation=shared_v2.evaluate_geometry(model,prefetched,device,amp,loss_fn,
                                                       without_d=args.without_d)
                monitor=-shared_v2.quality(validation,recall_floor) if args.shared_with_d else -shared_v2.quality(validation)
                validation['selection_score']=-monitor
                point=validation['all']['at_precision90']
                threshold=point['threshold'] if point else None
            else:
                validation=evaluate(model,prefetched,device,amp,args.without_d)
                monitor=validation['loss']
                threshold=.5
            scheduler.step(validation['loss'])
            row={'epoch':epoch,'train_loss':total/max(edges,1),'validation':validation,'lr':optimizer.param_groups[0]['lr'],'seconds':time.perf_counter()-begin};history.append(row)
            if monitor<best:
                best=monitor
                atomic_torch(out/'best_interaction_network_joint_no_time.pth',model.state_dict())
                save_json(out/'best_model_selection.json',{'epoch':epoch,'validation':validation,'threshold':threshold,'test_used':False})
            state={'config':config,'epoch':epoch,'best_validation_loss':best,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if amp else [],'loader_rng':generator.get_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state()}
            atomic_torch(out/'training_state_joint_no_time.pth',state);save_json(out/'training_history.json',history);print(json.dumps(row),flush=True)
        save_json(out/'training_progress.json',{'status':'complete','epoch':args.epochs,'updated_unix':time.time()})
    except BaseException as exc:
        save_json(out/'training_error.json',{'type':type(exc).__name__,'message':str(exc),'updated_unix':time.time()});raise

if __name__=='__main__':main()
