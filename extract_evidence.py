"""Extract recorded evidence, without reconstructing unprinted metrics."""
from pathlib import Path
from io import StringIO
import re, json, hashlib, base64, ast
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
FIG = DATA / 'figures_goc'
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(exist_ok=True)
SEEDS = [17, 29, 43]
runs, summaries, calibration, histories, sources, experiments = [], [], [], [], [], []
configs, architecture, core_hashes = [], [], []
for path in sorted((BASE / 'training').rglob('*.ipynb')):
    nb = json.loads(path.read_text())
    code = '\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    model = re.search(r"RUN_NAMES\s*=\s*\[\s*['\"]([^'\"]+)", code)[1]
    person = int(re.search(r'PERSON_ID\s*=\s*(\d+)', code)[1])
    errors = [o for c in nb['cells'] for o in c.get('outputs',[]) if o.get('output_type')=='error']
    found, complete = [], []
    last_plots = {}
    for ci, cell in enumerate(nb['cells']):
        src = ''.join(cell.get('source',[]))
        if cell['cell_type'] != 'code': continue
        # The final displayed table is authoritative for aggregate fields.
        for o in cell.get('outputs',[]):
            d = o.get('data',{})
            if 'text/html' in d:
                html = ''.join(d['text/html'])
                try: tables = pd.read_html(StringIO(html),flavor="lxml")
                except ValueError: tables=[]
                for t in tables:
                    t = t.loc[:, ~t.columns.astype(str).str.startswith('Unnamed')]
                    cols = set(t.columns)
                    if 'Gap (pp)' in cols and 'Macro-F1 (%)' in cols:
                        for row in t.to_dict('records'):
                            if row['Mô hình']==model: found.append(row)
                    if 'ece_mean_percent' in cols:
                        for row in t.to_dict('records'):
                            if row['Mô hình']==model: calibration.append(dict(model=model, **{k:v for k,v in row.items() if k!='Mô hình'}))
                    if {'epochs_done','epochs_planned','status'}.issubset(cols):
                        complete = [r for r in t.to_dict('records') if r['model']==model]
                    if 'Tham số Plain' in cols and not architecture:
                        architecture = t.to_dict('records')
                    if {'name','depth','residual','augmentation'}.issubset(cols) and not experiments:
                        experiments = t.to_dict('records')
        if 'ALL_COMPLETED = run_study' in src:
            seed, ep = None, None
            awaiting_curve = False
            for o in cell.get('outputs',[]):
                if o['output_type']=='stream':
                    txt=''.join(o.get('text',[]))
                    # stdout chunks can contain several epoch logs and completed runs.
                    token=re.compile(r'seed\s*[= ]\s*(17|29|43)|Epoch\s+(\d+)/40\s*\|\s*train sạch\s+([\d.]+)%\s*\|\s*dev\s+([\d.]+)%\s*\|\s*CE dev\s+([\d.]+)\s*\|\s*LR\s+([\d.]+)|HOÀN TẤT\s+(\w+)\s*\|\s*heldout Top-1\s+([\d.]+)%\s*\|\s*Top-5\s+([\d.]+)%\s*\|\s*best epoch\s+(\d+)')
                    for m in token.finditer(txt):
                        g=m.groups()
                        if g[0]:
                            seed=int(g[0]); ep=None; awaiting_curve=False
                        elif g[1]:
                            ep=int(g[1]); awaiting_curve = ep == 40; histories.append(dict(model=model,seed=seed,epoch=ep,probe_acc=float(g[2]),dev_acc=float(g[3]),dev_ce=float(g[4]),lr=float(g[5]),source=path.name))
                        else:
                            assert g[6]==model
                            awaiting_curve = False
                            runs.append(dict(model=model,seed=seed,top1=float(g[7]),top5=float(g[8]),best_epoch=int(g[9]),source=path.name,person=person))
                elif 'image/png' in o.get('data',{}) and awaiting_curve:
                    last_plots[seed] = ''.join(o['data']['image/png'])
                    awaiting_curve = False
    assert len(found), (path.name,model,'missing summary')
    summaries.append(dict(model=model,**{k:v for k,v in found[-1].items() if k!='Mô hình'}))
    assert len(complete)==3 and all(r['status']=='complete' and r['epochs_done']==40 for r in complete), (model,complete)
    sources.append(dict(model=model,person=person,filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),saved_error_count=len(errors),complete_runs=len(complete)))
    assert not errors
    if model in {'P10','R10','P18','R18','P34','R34'}:
        assert set(last_plots) == set(SEEDS), (model, last_plots.keys())
        for seed, b64 in last_plots.items():
            (FIG / f'original_{model}_seed{seed}.png').write_bytes(base64.b64decode(b64))
    if model == 'A_REG':
        result_cell = next(c for c in nb['cells'] if 'Q1 — CE Plain' in ''.join(c['source']))
        images = [o['data']['image/png'] for o in result_cell['outputs']
                  if 'image/png' in o.get('data',{})]
        assert len(images) == 4, 'Cần đủ bốn hình trong mục 17 của A_REG.'
        for name, b64 in zip(['A_REG_seed17_recall.png', 'A_REG_seed17_anh_sai.png'], images[-2:]):
            (FIG / name).write_bytes(base64.b64decode(''.join(b64)))

    for cell in nb['cells']:
        if cell['cell_type']=='code' and "Nơi lưu kết quả:" in ''.join(cell.get('source',[])):
            for o in cell.get('outputs',[]):
                txt=''.join(o.get('text',[])); start=txt.find('{'); end=txt.find('\n}')
                if start>=0 and end>=0:
                    configs.append(json.loads(txt[start:end+2]))
    tree=ast.parse(code)
    core=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef))]
    core_hashes.append(hashlib.sha256(ast.dump(ast.Module(body=core,type_ignores=[])).encode()).hexdigest())

df=pd.DataFrame(runs).drop_duplicates(['model','seed'],keep='last').sort_values(['model','seed'])
h=pd.DataFrame(histories).drop_duplicates(['model','seed','epoch'],keep='last').sort_values(['model','seed','epoch'])
assert len(sources)==15 and len(df)==45
assert all(sorted(g.seed.tolist())==SEEDS for _,g in df.groupby('model'))
assert len(set(core_hashes))==1, 'Core definitions differ'
assert len(configs)==15 and all(c==configs[0] for c in configs)
cal=pd.DataFrame(calibration).drop_duplicates('model',keep='last').sort_values('model')
for name,t in [('runs_recorded',df),('aggregate_recorded',pd.DataFrame(summaries)),('calibration_recorded',cal),('epoch_logs_recorded',h),('source_manifest',pd.DataFrame(sources)),('architecture',pd.DataFrame(architecture)),('experiments',pd.DataFrame(experiments))]:
    t.to_csv(DATA/f'{name}.csv', index=False,encoding='utf-8-sig')
evidence=dict(config=configs[0],runs=df.to_dict('records'),aggregates=summaries,calibration=cal.to_dict('records'),histories=h.to_dict('records'),sources=sources,architecture=architecture,experiments=experiments,verification={'n_notebooks':15,'n_runs':45,'n_epochs_planned':1800,'no_saved_errors':True,'same_core_definition_hash':core_hashes[0],'config_equal':True,'history_rows_observed':len(h),'missing_stdout_epochs':1800-len(h),'raw_result_json_available':False,'raw_predictions_available':False})
(DATA/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
print(json.dumps(evidence['verification'],ensure_ascii=False,indent=2))
print(pd.DataFrame(summaries).to_string(index=False))
print(cal.to_string(index=False))
print('Architecture',architecture)
print('Experiments',experiments)
