"""Paired polar/cartesian PPO experiment, with separate training/evaluation stages."""
from __future__ import annotations
import argparse,copy,json,os,sys
from datetime import datetime,timezone
from pathlib import Path

from policies.action_mapping import selected_parameterization
from scripts.run_task2_supplement import (
    _provenance,execute_logged,run_plan,sha256_file,verify_inputs,
)

TRAINING_SEEDS=(42,142,242)
SCENE_SEEDS=tuple(range(10030,10050))
POLICY_SEEDS=(20006,20007,20008)
INITIALIZATION_SEEDS=(342,442,542)

def build_protocol(polar,cartesian,greedy,output_root,*,smoke=False):
    output=Path(output_root)
    if not output.is_absolute():raise ValueError('An absolute output directory is required.')
    if output.exists():raise FileExistsError(output)
    configs={'polar':copy.deepcopy(polar),'cartesian':copy.deepcopy(cartesian)}
    for mode,cfg in configs.items():
        if selected_parameterization(cfg)!=mode:
            raise ValueError('The parameterization labels must be explicit and correct.')
        if (cfg['train']['episodes']!=100 or cfg['env']['max_steps']!=256
                or cfg['model']['extractor']!='attention'
                or cfg['model'].get('use_neighbors',True) is not True):
            raise ValueError('Use the declared 100x256 attention/neighbor baseline.')
    def normalized(cfg):
        cfg=copy.deepcopy(cfg)
        cfg.pop('seed',None)
        cfg['model'].pop('action_parameterization')
        cfg['train'].pop('checkpoint',None)
        return cfg
    if normalized(configs['polar'])!=normalized(configs['cartesian']):
        raise ValueError('Environment, architecture and PPO settings must be matched.')
    if greedy['env']!=polar['env']:
        raise ValueError('The rule environment must be matched.')
    train_seeds=list(TRAINING_SEEDS[:1] if smoke else TRAINING_SEEDS)
    scenes=[10010] if smoke else list(SCENE_SEEDS)
    policies=list(POLICY_SEEDS[:1] if smoke else POLICY_SEEDS)
    inits=list(INITIALIZATION_SEEDS[:1] if smoke else INITIALIZATION_SEEDS)
    if smoke:
        for cfg in configs.values():
            cfg['env']['max_steps']=8
            cfg['train']['episodes']=1
    training=[]
    for mode,cfg in configs.items():
        for seed in train_seeds:
            config=copy.deepcopy(cfg);config['seed']=seed
            name=f'{mode}-seed{seed}'
            training.append(dict(id=name,variant=mode,training_seed=seed,config=config,
                                 output_dir=str(output/'training'/name)))
    jobs=[]
    def add(kind,group,cfg,*,training_seed=None,initialization_seed=None,
            mode='sampled',policy_seed=None,checkpoint=None):
        identity=f'train{training_seed}' if training_seed is not None else (
            f'init{initialization_seed}' if initialization_seed is not None else 'no-training')
        name=f'{kind}-{group}-{identity}-{mode}'
        if policy_seed is not None:name+=f'-policy{policy_seed}'
        folder=output/'evaluation/jobs'/name
        jobs.append(dict(id=name,kind=kind,group=group,training_seed=training_seed,
                         initialization_seed=initialization_seed,policy_seed=policy_seed,
                         action_mode=mode,config=copy.deepcopy(cfg),checkpoint=checkpoint,
                         checkpoint_sha256=None,scene_seeds=scenes,device='cpu',
                         training_steps_added=0,job_dir=str(folder),output_dir=str(folder/'evaluation')))
    for model in training:
        for policy in [None,*policies]:
            add('trained',model['variant'],model['config'],training_seed=model['training_seed'],
                mode='deterministic' if policy is None else 'sampled',policy_seed=policy,
                checkpoint=str(Path(model['output_dir'])/'model.pt'))
    rule=copy.deepcopy(greedy)
    rule['env']['max_steps']=8 if smoke else 256
    add('greedy','greedy',rule,mode='deterministic_rule')
    for variant,config in configs.items():
        for seed in inits:
            cfg=copy.deepcopy(config);cfg['seed']=seed
            for policy in policies:
                add('untrained',variant,cfg,initialization_seed=seed,policy_seed=policy)
    # Keep this baseline uniform in physical speed and heading, for both variants.
    for policy in policies:
        add('uniform_random','uniform_random',configs['polar'],
            mode='uniform_random',policy_seed=policy)
    return dict(schema_version=1,experiment='task2_polar_cartesian_shared_ppo',
                smoke=smoke,eligible_for_report=not smoke,output_root=str(output),
                training_seeds=train_seeds,scene_seeds=scenes,policy_seeds=policies,
                initialization_seeds=inits,training_jobs=training,evaluation_jobs=jobs,
                planned_training_environment_steps=sum(
                    j['config']['train']['episodes']*j['config']['env']['max_steps'] for j in training),
                evaluation_scene_episodes=len(jobs)*len(scenes),
                primary_evaluation_mode='sampled',secondary_evaluation_mode='deterministic',
                primary_metrics=['acs','fairness'],
                limits=['Action representation is the sole configured intervention.',
                        'It changes physical speed and heading distributions together.',
                        'Untrained controls distinguish initialization/representation from learning.',
                        'Policy repetitions and scenes are not independent training seeds.',
                        'No pretraining, old learned checkpoint initialization or test-set tuning.'])

def save(path,data):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def training_config_text(config):
    # The train CLI uses YAML: JSON exponents such as 1e-07 can become strings.
    import yaml
    return yaml.safe_dump(config,sort_keys=False,allow_unicode=True)

def run_experiment(plan,repo):
    output=Path(plan['output_root'])
    allowed=Path('/home/uav4090/Lly').resolve()
    if not output.resolve().is_relative_to(allowed) or not repo.resolve().is_relative_to(allowed):
        raise ValueError('Runtime writes and source must be inside your Lly directory.')
    output.mkdir(exist_ok=False)
    (output/'processes').mkdir();(output/'training').mkdir();(output/'tmp').mkdir()
    for key in ('TMPDIR','TMP','TEMP'):os.environ[key]=str(output/'tmp')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    source=_provenance(repo)
    source['orchestrator_sha256']=sha256_file(__file__)
    plan['provenance']=source
    plan['created_utc']=datetime.now(timezone.utc).isoformat()
    save(output/'protocol.json',plan)
    frozen=dict(input_sha256={str(output/'protocol.json'):sha256_file(output/'protocol.json')},
                repo_root=str(repo),provenance=source)
    status=dict(status='running',stage='training',eligible_for_report=plan['eligible_for_report'],
                planned_training_runs=len(plan['training_jobs']),completed_training=[],
                new_training_environment_steps=0)
    code=1
    try:
        trained={}
        for index,job in enumerate(plan['training_jobs'],1):
            verify_inputs(frozen)
            cfg=output/(job['id']+'-input-config.yaml')
            with cfg.open('x',encoding='utf-8',newline='\n') as handle:
                handle.write(training_config_text(job['config']))
            frozen['input_sha256'][str(cfg)]=sha256_file(cfg)
            command=[sys.executable,'-B','-m','scripts.train','--config',str(cfg),
                     '--episodes',str(job['config']['train']['episodes']),
                     '--steps',str(job['config']['env']['max_steps']),
                     '--seed',str(job['training_seed']),'--device','cpu',
                     '--output-dir',job['output_dir']]
            print(f"[train {index}/{len(plan['training_jobs'])}] {job['id']}",flush=True)
            process=execute_logged(command,repo,output/'processes'/job['id'])
            if process['exit_code']!=0:
                raise RuntimeError(f"Training failed: {job['id']}; see its process stderr/stdout logs.")
            folder=Path(job['output_dir'])
            metadata=json.loads((folder/'training.json').read_text(encoding='utf-8'))
            config=metadata['effective_config']
            requested=copy.deepcopy(job['config'])
            observed=copy.deepcopy(config)
            requested['train'].pop('checkpoint',None)
            observed['train'].pop('checkpoint',None)
            if (metadata['status']!='completed' or metadata['training']['initialization']!='random'
                    or metadata['training']['master_seed']!=job['training_seed']
                    or selected_parameterization(config)!=job['variant'] or observed!=requested
                    or metadata['training']['device']!='cpu'
                    or metadata['provenance']['versions']['torch_num_threads']!=1):
                raise ValueError('The completed training identity or initialization changed.')
            digest=sha256_file(folder/'model.pt')
            if digest!=metadata['checkpoint']['sha256']:
                raise ValueError('Training checkpoint digest mismatch.')
            trained[job['variant'],job['training_seed']]=(config,digest)
            status['completed_training'].append(dict(id=job['id'],checkpoint_sha256=digest,
                environment_steps=metadata['training']['environment_steps']))
            status['new_training_environment_steps']+=metadata['training']['environment_steps']
            for name in ('model.pt','config.yaml','training.json','training.csv'):
                frozen['input_sha256'][str(folder/name)]=sha256_file(folder/name)
        verify_inputs(frozen)
        jobs=copy.deepcopy(plan['evaluation_jobs'])
        for job in jobs:
            if job['kind']=='trained':
                config,digest=trained[job['group'],job['training_seed']]
                job['config']=config;job['checkpoint_sha256']=digest
        evaluation_plan=dict(schema_version=1,experiment=plan['experiment']+'/evaluation',
            stage='evaluation_only',training_steps_added=0,
            training_environment_steps_in_preceding_stage=status['new_training_environment_steps'],
            smoke=plan['smoke'],eligible_for_report=plan['eligible_for_report'],
            scene_seeds=plan['scene_seeds'],policy_seeds=plan['policy_seeds'],
            training_seeds=plan['training_seeds'],initialization_seeds=plan['initialization_seeds'],
            job_count=len(jobs),scene_episode_count=plan['evaluation_scene_episodes'],
            output_dir=str(output/'evaluation'),repo_root=str(repo),python=sys.executable,
            input_sha256=frozen['input_sha256'],provenance=source,jobs=jobs)
        status['stage']='evaluation'
        print(f"BEGIN_EVALUATION jobs={len(jobs)} scenes={plan['evaluation_scene_episodes']}",flush=True)
        eval_code=run_plan(evaluation_plan)
        if eval_code!=0:raise RuntimeError('An evaluation failed; inspect evaluation/status.json.')
        verify_inputs(frozen)
        status.update(status='complete',stage='complete',evaluation_jobs=len(jobs),
                      evaluation_scene_episodes=plan['evaluation_scene_episodes'])
        code=0
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        print(type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
    finally:
        status['finished_utc']=datetime.now(timezone.utc).isoformat()
        save(output/'status.json',status)
        save(output/'artifact-manifest.json',dict(sha256={
            p.relative_to(output).as_posix():sha256_file(p)
            for p in sorted(output.rglob('*')) if p.is_file()}))
    if code==0:print('ACTION_EXPERIMENT_OK',str(output),flush=True)
    return code

def main():
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    def read(name):
        return yaml.safe_load((repo/'configs'/name).read_text(encoding='utf-8'))
    plan=build_protocol(read('action_polar_attention.yaml'),read('action_cartesian_attention.yaml'),
                        read('physical_greedy.yaml'),args.output_dir,smoke=args.smoke)
    if args.plan_only:
        print(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False));return 0
    return run_experiment(plan,repo)

if __name__=='__main__':sys.exit(main())
