"""Rebuilds docs/AQL_FUNCTIONS.pdf (needs xelatex).   python docs/functions/build.py

Line numbers come from the code. Descriptions come from descriptions.tsv next to this
file (file, function, text; "(whole file)" for a file with no functions). A function
with no description is listed at the end so you can add a line for it.
"""
import ast, json, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, '..', '..'))

out=[]
def clip(s,n): 
    s=re.sub(r'\s+',' ',s).strip(); return s[:n]
def add(f,name,a,b,sig,hint):
    out.append(dict(f=f,n=name,a=a,b=b,sig=clip(sig,70),h=hint))
files=subprocess.check_output(['git','ls-files','-co','--exclude-standard'],text=True).split('\n')
files=[f for f in files if f.endswith(('.py','.aql','.ps1','.js')) and os.path.isfile(f)
       and not any(s in f for s in ('node_modules','_to_delete','docs/functions/'))]
for f in files:
    src=open(f,encoding='utf-8-sig').read(); L=src.split('\n')
    if f.endswith('.py'):
        def walk(node,pre):
            for c in ast.iter_child_nodes(node):
                if isinstance(c,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    d=ast.get_docstring(c)
                    start=c.body[1].lineno if d and len(c.body)>1 else c.body[0].lineno
                    body=' ; '.join(x.strip() for x in L[start-1:c.end_lineno] if x.strip() and not x.strip().startswith(('#','"""')))
                    hint=('"'+clip(d,160)+'"') if d else clip(body,200)
                    add(f,pre+c.name,c.lineno,c.end_lineno,'('+', '.join(x.arg for x in c.args.args)+')',hint)
                    walk(c,pre+c.name+'.')
                elif isinstance(c,ast.ClassDef): walk(c,pre+c.name+'.')
                else: walk(c,pre)
        walk(ast.parse(src),'')
    else:
        aql=f.endswith('.aql')
        # strip strings and comments, keeping line structure
        pat=r'"(?:\\.|[^"\\\n])*"|#[^\n]*' if aql else r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|`(?:\\.|[^`\\])*`|'+(r'//[^\n]*|/\*.*?\*/' if f.endswith('.js') else r'#[^\n]*')
        code=re.sub(pat,lambda m:'""'+'\n'*m[0].count('\n') if m[0][0] in '"\'`' else '',src,flags=re.S if not aql else 0)
        C=code.split('\n')
        rx=r'^(?:export\s+)?([A-Za-z_]\w*)\(' if aql else r'^\s*(?:async\s+)?function\s+([\w-]+)|^\s*const\s+(\w+)\s*=\s*(?:async\s*)?\([^()]*(?:\([^()]*\))?[^()]*\)\s*=>'
        for i,line in enumerate(C):
            m=re.match(rx,line)
            if not m: continue
            rest='\n'.join(C[i:])
            depth=0;j=0;seen_eq=False;end=None
            while j<len(rest):
                ch=rest[j]
                if ch in '([{': depth+=1
                elif ch in ')]}': depth-=1
                elif ch=='=' and depth==0: seen_eq=True
                elif ch=='\n' and depth==0:
                    before=rest[:j].rstrip()
                    after=rest[j:].lstrip()
                    if not aql or not(before.endswith(('=','+','-','*','/','and','or',',')) or after.startswith(('and ','or ','+ ','|>'))):
                        end=j;break
                j+=1
            chunk=rest[:end] if end is not None else rest
            if aql and not re.match(r'(?:export\s+)?\w+\((?:[^()]|\([^()]*\))*\)\s*(?:->[^=\n{]*)?=(?!=)',chunk): continue
            n=chunk.count('\n')
            com=[];k=i-1
            while k>=0 and L[k].strip().startswith(('#','//')): com.insert(0,L[k].strip().lstrip('#/ '));k-=1
            body=' ; '.join(x.strip() for x in L[i:i+n+1] if x.strip() and not x.strip().startswith('#'))
            hint=('"'+clip(' '.join(com),150)+'" ' if com else '')+clip(body,130 if com else 200)
            add(f,m[1] or m[2],i+1,i+n+1,'',hint)

# shortcut: functions with the same name in one file are matched in order; rename if they swap
D={}
for line in open(os.path.join(HERE,'descriptions.tsv'),encoding='utf-8-sig').read().split('\n'):
    if line.strip():
        f,n,t=line.split('\t'); D.setdefault((f,n),[]).append(t)
missing=[]
def describe(f,n):
    if D.get((f,n)): return D[(f,n)].pop(0)
    missing.append(f'{f}\t{n}'); return '(no description yet)'
rows={}
for x in out: rows.setdefault(x['f'],[]).append((x['n'],x['a'],x['b'],describe(x['f'],x['n'])))
F=out
for f in files:
    if f in rows: continue
    k=len(open(f,encoding='utf-8-sig').read().rstrip('\n').split('\n'))
    rows[f]=[('(whole file, no functions)',1,k,describe(f,'(whole file)'))]
tmp=tempfile.mkdtemp()
M={'\\':r'\textbackslash{}','_':r'\_','#':r'\#','%':r'\%','&':r'\&','$':r'\$','{':r'\{','}':r'\}','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}
def esc(s): return ''.join(M.get(c,c) for c in s)
def brk(s): return ''.join(M.get(c,c)+(r'\allowbreak{}' if c in '_./\\' else '') for c in s)
ORDER=['aql.py','aqlc/','runtime/','selfhost/','tools/','tests/','examples/','docs/','']
names=sorted(rows,key=lambda f:(next(k for k,p in enumerate(ORDER) if f.startswith(p)),f))
T=[r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.4cm]{geometry}
\usepackage{fontspec,needspace,longtable,array,booktabs,xcolor,colortbl}
\usepackage[hidelinks,bookmarks]{hyperref}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.15}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\setcounter{tocdepth}{2}
\begin{document}
\begin{center}{\LARGE\bfseries Aql --- Function Reference}\\[4pt]
Every function in the project: file, name, lines and what it is used for.\end{center}
\tableofcontents
\newpage''']
GROUP={'aql.py':'Command line','aqlc/':'Python compiler (aqlc)','runtime/':'Runtime library (written in Aql)','selfhost/':'Self-hosted compiler (written in Aql)','tools/':'Tools','tests/':'Tests','examples/':'Examples','docs/':'Documentation scripts','':'Other'}
last=None
for f in names:
    g=next(p for p in ORDER if f.startswith(p))
    if g!=last: T.append(r'\section{%s}'%GROUP[g]); last=g
    win=f.replace('/','\\')
    T.append(r"\Needspace{8\baselineskip}"); T.append(r'\subsection{\texorpdfstring{\texttt{%s}}{%s}}'%(brk(win),win.replace('\\','/').replace('_',r'\_')))
    T.append(r'''{\footnotesize\begin{longtable}{L{3.5cm}L{4.9cm}L{1.7cm}L{6.4cm}}
\toprule \textbf{File} & \textbf{Function} & \textbf{Lines} & \textbf{What it's used for}\\ \midrule \endhead
\bottomrule \endfoot''')
    for n,a,b,d in sorted(rows[f],key=lambda r:r[1]):
        T.append(r'\texttt{%s} & \texttt{%s} & %s & %s\\'%(brk(win),brk(n),f'{a}--{b}' if a!=b else a,esc(d)))
    T.append(r'\end{longtable}}')
T.append(r'\end{document}')
open(os.path.join(tmp,'AQL_FUNCTIONS.tex'),'w',encoding='utf-8').write('\n'.join(T))
# self-check: line ranges
bad=[]
for x in F:
    if not x['f'].endswith('.py'):
        L=open(x['f'],encoding='utf-8-sig').read().split('\n')
        end=re.sub(r'\s+#.*$|\s+//.*$','',L[x['b']-1]).rstrip()
        if x['a']!=x['b'] and not end.endswith(('}',')','};','});',']')): bad.append((x['f'],x['n'],x['a'],x['b'],end[-60:]))
for f,r in rows.items():
    a=[y[1] for y in r]
    if len(set(a))!=len(a): bad.append((f,'duplicate start'))
print('rows',sum(map(len,rows.values())),'files',len(rows),'suspicious',len(bad))
for b in bad: print(b)

for i in range(3):
    subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','AQL_FUNCTIONS.tex'],
                   cwd=tmp,check=True,stdout=subprocess.DEVNULL)
shutil.copy(os.path.join(tmp,'AQL_FUNCTIONS.pdf'),'docs/AQL_FUNCTIONS.pdf')
shutil.rmtree(tmp,ignore_errors=True)
stale=[f'{f}\t{n}' for (f,n),v in D.items() if v]
for title,items in (('Add to descriptions.tsv',missing),('No longer in the code',stale)):
    if items: print(f'{title} ({len(items)}):'); print('\n'.join(items))
print('wrote docs/AQL_FUNCTIONS.pdf')
