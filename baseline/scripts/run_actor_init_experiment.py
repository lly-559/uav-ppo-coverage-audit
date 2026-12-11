"""Private initialization study: reuse six frozen models, train three fresh ones."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path,PurePosixPath
import sys
from datetime import datetime,timezone
import yaml
from policies.actor_initialization import selected_actor_init_scale
from scripts.run_action_experiment import training_config_text
from scripts.run_task2_supplement import _provenance,execute_logged,run_plan,sha256_file,verify_inputs

GROUPS=('polar','cartesian','cartesian_small_head')

def require(value,message):
    if not value:raise ValueError(message)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)

def normalized(config):
    c=copy.deepcopy(config);c.pop('seed',None);c['train'].pop('checkpoint',None)
    c['model'].pop('actor_init_scale',None);c['model'].pop('action_parameterization',None)
    return c

def build_actor_protocol(manifest,small,greedy,output_root,*,smoke=False):
    output=Path(output_root)
    require(output.is_absolute(),'An absolute output directory is required.')
    if output.exists():raise FileExistsError(output)
    baseline=copy.deepcopy(manifest['baseline_models'])
    require(len(baseline)==6 and len({j['id'] for j in baseline})==6
            and {(j['group'],j['training_seed']) for j in baseline}=={(g,s) for g in ['polar','cartesian'] for s in [42,142,242]},
            'Six distinct frozen baseline models are required.')
    reference=normalized(baseline[0]['config'])
    for j in baseline:
        c=j['config'];model=c['model']
        require(model.get('extractor')=='attention' and model['emb_dim']==32 and model.get('use_neighbors',True) is True
                and model['action_parameterization']==j['group'] and selected_actor_init_scale(c)==1.
                and c['seed']==j['training_seed'] and c['env']['max_steps']==256 and c['train']['episodes']==100
                and j['training_environment_steps']==25600 and normalized(c)==reference,'Baseline architecture, budget or settings differ.')
        for name in ['checkpoint','training_json']:
            p=PurePosixPath(j[name]);require(p.is_absolute() and p.is_relative_to(PurePosixPath('/home/uav4090/Lly')) and '..' not in p.parts,'Frozen baseline path is outside Lly.')
        for name in ['checkpoint_sha256','training_json_sha256']:
            d=j[name];require(len(d)==64 and set(d)<=set('0123456789abcdef'),'Invalid frozen baseline digest.')
    require(selected_actor_init_scale(small)==.01 and small['model']['action_parameterization']=='cartesian'
            and normalized(small)==reference,'Small-head condition must change only actor initialization within Cartesian coordinates.')
    require(greedy['env']==small['env'],'Greedy environment differs.')
    seeds=[42] if smoke else [42,142,242];scenes=[10010] if smoke else list(range(10050,10070))
    policies=[20009] if smoke else [20009,20010,20011];inits=[342] if smoke else [342,442,542]
    reused=[j for j in baseline if j['training_seed'] in seeds]
    configs={g:copy.deepcopy(next(j['config'] for j in baseline if j['group']==g and j['training_seed']==42)) for g in ['polar','cartesian']}
    configs['cartesian_small_head']=copy.deepcopy(small)
    for cfg in configs.values():
        if smoke:cfg['env']['max_steps']=8
    training=[]
    for seed in seeds:
        config=copy.deepcopy(configs['cartesian_small_head']);config['seed']=seed
        if smoke:config['train']['episodes']=1
        name=f'cartesian_small_head-seed{seed}'
        training.append(dict(id=name,group='cartesian_small_head',training_seed=seed,config=config,output_dir=str(output/'training'/name)))
    jobs=[]
    def add(kind,group,cfg,training_seed=None,initialization_seed=None,mode='sampled',policy_seed=None,checkpoint=None,digest=None,origin=None):
        identity=f'train{training_seed}' if training_seed is not None else (f'init{initialization_seed}' if initialization_seed is not None else 'no-training')
        name=f'{kind}-{group}-{identity}-{mode}'+(f'-policy{policy_seed}' if policy_seed is not None else '')
        folder=output/'evaluation/jobs'/name
        jobs.append(dict(id=name,kind=kind,group=group,training_seed=training_seed,initialization_seed=initialization_seed,
                         action_mode=mode,policy_seed=policy_seed,config=copy.deepcopy(cfg),checkpoint=checkpoint,
                         checkpoint_sha256=digest,training_origin=origin,scene_seeds=scenes,device='cpu',training_steps_added=0,
                         job_dir=str(folder),output_dir=str(folder/'evaluation')))
    for group in GROUPS:
        for seed in seeds:
            if group=='cartesian_small_head':
                train=next(j for j in training if j['training_seed']==seed)
                cfg=train['config'];checkpoint=str(Path(train['output_dir'])/'model.pt');digest=None;origin='new_random_initialization_training'
            else:
                frozen=next(j for j in reused if j['group']==group and j['training_seed']==seed)
                cfg=copy.deepcopy(frozen['config'])
                if smoke:cfg['env']['max_steps']=8
                checkpoint=frozen['checkpoint'];digest=frozen['checkpoint_sha256'];origin='reused_frozen_training'
            for policy in [None,*policies]:
                add('trained',group,cfg,training_seed=seed,mode='deterministic' if policy is None else 'sampled',policy_seed=policy,checkpoint=checkpoint,digest=digest,origin=origin)
    for group in GROUPS:
        for seed in inits:
            cfg=copy.deepcopy(configs[group]);cfg['seed']=seed
            for policy in policies:add('untrained',group,cfg,initialization_seed=seed,policy_seed=policy,origin='random_initialization_no_training')
    for policy in policies:add('uniform_random','uniform_random',configs['polar'],mode='uniform_random',policy_seed=policy,origin='physical_uniform_no_training')
    rule=copy.deepcopy(greedy)
    if smoke:rule['env']['max_steps']=8
    add('greedy','greedy',rule,mode='deterministic_rule',origin='deterministic_rule_no_training')
    return dict(schema_version=1,experiment='task2_small_random_actor_initialization',smoke=smoke,eligible_for_report=not smoke,
                output_root=str(output),reused_models=reused,new_training_jobs=training,evaluation_jobs=jobs,
                scene_seeds=scenes,policy_seeds=policies,initialization_seeds=inits,training_seeds=seeds,
                planned_new_training_environment_steps=sum(j['config']['train']['episodes']*j['config']['env']['max_steps'] for j in training),
                evaluation_scene_episodes=len(jobs)*len(scenes),primary_evaluation_mode='sampled',secondary_evaluation_mode='deterministic',
                primary_metrics=['acs','fairness'],isolation_comparison=['cartesian','cartesian_small_head'],context_comparison=['polar','cartesian_small_head'],
                limits=['Only the Cartesian pair isolates actor initialization; comparing optimized Cartesian with polar changes two factors.',
                        'Scale both randomly initialized actor weights and biases by 0.01; no expert data, pretraining or learned initialization.',
                        'Small-head trained and matching untrained controls separate representation/initialization from learning.',
                        'Baseline weights remain frozen; current added training counts exclude their historical training.',
                        'No checkpoint or hyperparameter selection using final scenes. Three independent training seeds give limited uncertainty.'])

def run_experiment(plan,manifest,manifest_path,repo):
    output=Path(plan['output_root']).resolve();repo=Path(repo).resolve();allowed=Path('/home/uav4090/Lly').resolve()
    require(output.is_relative_to(allowed) and repo.is_relative_to(allowed),'Runtime paths must be within Lly.')
    inputs={str(Path(manifest_path).resolve()):sha256_file(manifest_path)}
    reference_versions=None
    for frozen in manifest['baseline_models']:
        for field,digestfield in [('checkpoint','checkpoint_sha256'),('training_json','training_json_sha256')]:
            path=Path(frozen[field]).resolve();require(path.is_relative_to(allowed),'Frozen input resolves outside Lly.')
            require(sha256_file(path)==frozen[digestfield],'Frozen baseline input changed.')
            inputs[str(path)]=frozen[digestfield]
        meta=read(frozen['training_json'])
        require(meta['status']=='completed' and meta['training']['initialization']=='random'
                and meta['effective_config']==frozen['config'] and meta['training']['environment_steps']==25600,
                'Frozen baseline metadata is incomplete or inconsistent.')
        versions={k:meta['provenance']['versions'][k] for k in ['python','torch','numpy','gymnasium']}
        if reference_versions is None:reference_versions=versions
        require(versions==reference_versions,'Frozen baseline runtime versions differ.')
    for name,digest in manifest['original_runtime_source_sha256'].items():
        if name.startswith(('agents/','envs/','physics/','extractors/','transformers/')):
            require(sha256_file(repo/name)==digest,'A required PPO/environment/attention core changed.')
    output.mkdir(exist_ok=False);(output/'processes').mkdir();(output/'training').mkdir();(output/'tmp').mkdir()
    for key in ['TMPDIR','TMP','TEMP']:os.environ[key]=str(output/'tmp')
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
    source=_provenance(repo);plan['provenance']=source;plan['created_utc']=datetime.now(timezone.utc).isoformat()
    save(output/'protocol.json',plan);inputs[str(output/'protocol.json')]=sha256_file(output/'protocol.json')
    frozen=dict(input_sha256=inputs,repo_root=str(repo),provenance=source)
    status=dict(status='running',stage='training',eligible_for_report=False,
                reused_training_runs=len(plan['reused_models']),planned_new_training_runs=len(plan['new_training_jobs']),
                completed_new_training=[],new_training_environment_steps=0)
    exit_code=1
    try:
        trained={}
        for index,job in enumerate(plan['new_training_jobs'],1):
            verify_inputs(frozen)
            cfg=output/(job['id']+'-input-config.yaml')
            with cfg.open('x',encoding='utf-8',newline='\n') as f:f.write(training_config_text(job['config']))
            inputs[str(cfg)]=sha256_file(cfg)
            cmd=[sys.executable,'-B','-m','scripts.train','--config',str(cfg),'--episodes',str(job['config']['train']['episodes']),
                 '--steps',str(job['config']['env']['max_steps']),'--seed',str(job['training_seed']),'--device','cpu','--output-dir',job['output_dir']]
            print(f"[new train {index}/{len(plan['new_training_jobs'])}] {job['id']}",flush=True)
            process=execute_logged(cmd,repo,output/'processes'/job['id'])
            require(process['exit_code']==0,'New training failed; inspect its process logs.')
            folder=Path(job['output_dir']);meta=read(folder/'training.json');effective=meta['effective_config']
            observed=copy.deepcopy(effective);requested=copy.deepcopy(job['config'])
            observed['train'].pop('checkpoint');requested['train'].pop('checkpoint')
            require(meta['status']=='completed' and meta['training']['initialization']=='random'
                    and meta['training']['master_seed']==job['training_seed'] and meta['training']['device']=='cpu'
                    and meta['provenance']['versions']['torch_num_threads']==1 and observed==requested
                    and selected_actor_init_scale(effective)==.01,'New training initialization/configuration differs.')
            require({k:meta['provenance']['versions'][k] for k in reference_versions}==reference_versions,
                    'New training dependency versions differ from the frozen baseline.')
            digest=sha256_file(folder/'model.pt');require(digest==meta['checkpoint']['sha256'],'New checkpoint checksum differs.')
            trained[job['training_seed']]=(effective,digest)
            status['new_training_environment_steps']+=meta['training']['environment_steps']
            status['completed_new_training'].append(dict(id=job['id'],checkpoint_sha256=digest,environment_steps=meta['training']['environment_steps']))
            for name in ['model.pt','config.yaml','training.json','training.csv']:inputs[str(folder/name)]=sha256_file(folder/name)
        require(status['new_training_environment_steps']==plan['planned_new_training_environment_steps'],'New training budget differs.')
        verify_inputs(frozen);jobs=copy.deepcopy(plan['evaluation_jobs'])
        for job in jobs:
            if job['kind']=='trained' and job['group']=='cartesian_small_head':
                job['config'],job['checkpoint_sha256']=trained[job['training_seed']]
        evaluation_plan=dict(schema_version=1,experiment=plan['experiment']+'/evaluation',stage='evaluation_only',training_steps_added=0,
             new_training_environment_steps_in_preceding_stage=status['new_training_environment_steps'],
             smoke=plan['smoke'],eligible_for_report=plan['eligible_for_report'],scene_seeds=plan['scene_seeds'],policy_seeds=plan['policy_seeds'],
             training_seeds=plan['training_seeds'],initialization_seeds=plan['initialization_seeds'],job_count=len(jobs),
             scene_episode_count=plan['evaluation_scene_episodes'],output_dir=str(output/'evaluation'),repo_root=str(repo),python=sys.executable,
             input_sha256=inputs,provenance=source,jobs=jobs)
        status['stage']='evaluation';print(f"BEGIN_EVALUATION jobs={len(jobs)} scenes={plan['evaluation_scene_episodes']}",flush=True)
        require(run_plan(evaluation_plan)==0,'Evaluation failed; inspect evaluation/status.json.')
        for job in jobs:
            versions=read(Path(job['output_dir'])/'evaluation.json')['provenance']['versions']
            require(all(versions[k]==v for k,v in reference_versions.items() if k in versions),
                    'An evaluation dependency version differs from the frozen training runtime.')
        verify_inputs(frozen)
        status.update(status='complete',stage='complete',eligible_for_report=plan['eligible_for_report'],
                      evaluation_jobs=len(jobs),evaluation_scene_episodes=plan['evaluation_scene_episodes']);exit_code=0
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__,error=str(exc));print(type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
    finally:
        status['finished_utc']=datetime.now(timezone.utc).isoformat();save(output/'status.json',status)
        hashes={p.relative_to(output).as_posix():sha256_file(p) for p in sorted(output.rglob('*')) if p.is_file()}
        save(output/'artifact-manifest.json',dict(sha256=hashes,manifest_excludes_itself=True))
    if exit_code==0:print('ACTOR_INIT_EXPERIMENT_OK',str(output),flush=True)
    return exit_code

def main():
    repo=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',default=str(repo.parent/'frozen-baselines.json'))
    p.add_argument('--output-dir',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--plan-only',action='store_true')
    args=p.parse_args();manifest=read(args.manifest)
    small=yaml.safe_load((repo/'configs/actor_small_cartesian.yaml').read_text(encoding='utf-8'))
    greedy=yaml.safe_load((repo/'configs/physical_greedy.yaml').read_text(encoding='utf-8'))
    plan=build_actor_protocol(manifest,small,greedy,args.output_dir,smoke=args.smoke)
    if args.plan_only:print(json.dumps(plan,indent=2,ensure_ascii=False));return 0
    return run_experiment(plan,manifest,args.manifest,repo)

if __name__=='__main__':sys.exit(main())
