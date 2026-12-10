"""Train a small, original causal character language model (no dependencies)."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random

START, STOP, UNKNOWN = "\u0002", "\u0003", "\u0004"

def softmax(logits):
    peak=max(logits)
    weights=[math.exp(x-peak) for x in logits]
    mass=sum(weights)
    return [x/mass for x in weights]

class Model:
    def __init__(self, alphabet, dim=20, context=16, seed=19):
        self.alphabet=alphabet
        self.index={c:i for i,c in enumerate(alphabet)}
        self.dim=dim
        self.context=context
        r=random.Random(seed)
        self.e=[[r.uniform(-.25,.25) for _ in range(dim)] for _ in alphabet]
        self.w=[[r.uniform(-.25,.25) for _ in range(dim)] for _ in alphabet]
        self.b=[0.0 for _ in alphabet]
        self.shape=[(i+1)/(context*(context+1)/2) for i in range(context)]

    def encode(self, text):
        return [self.index.get(c,self.index[UNKNOWN]) for c in text]

    def forward(self, ids):
        tail=list(ids[-self.context:])
        window=[self.index[START]]*(self.context-len(tail))+tail
        weighted=[0.0]*self.dim
        for key,strength in zip(window,self.shape):
            for j,value in enumerate(self.e[key]):
                weighted[j]+=strength*value
        hidden=[math.tanh(3*x) for x in weighted]
        logits=[bias+sum(a*b for a,b in zip(row,hidden)) for row,bias in zip(self.w,self.b)]
        return window,hidden,softmax(logits)

    def update(self, ids, target, rate):
        window,h,p=self.forward(ids)
        loss=-math.log(max(p[target],1e-12))
        p[target]-=1
        grad_h=[0.0]*self.dim
        for i,g in enumerate(p):
            for j in range(self.dim):
                grad_h[j]+=self.w[i][j]*g
                self.w[i][j]-=rate*g*h[j]
            self.b[i]-=rate*g
        d=[3*(1-y*y)*g for y,g in zip(h,grad_h)]
        for i,a in zip(window,self.shape):
            for j,g in enumerate(d):
                self.e[i][j]-=rate*a*g
        return loss

    def checkpoint(self):
        return {"format":"astracore-nova-char-v1","alphabet":self.alphabet,"dim":self.dim,"context":self.context,
                "embeddings":self.e,"weights":self.w,"bias":self.b}

    @classmethod
    def restore(cls, data):
        if data.get("format")!="astracore-nova-char-v1":
            raise ValueError("Unknown checkpoint")
        alphabet=data["alphabet"]
        dim=data["dim"];context=data["context"]
        if not isinstance(alphabet,list) or not 3<=len(alphabet)<=512 or any(not isinstance(x,str) or len(x)!=1 for x in alphabet) or len(set(alphabet))!=len(alphabet) or not all(x in alphabet for x in (START,STOP,UNKNOWN)) or type(dim) is not int or not 1<=dim<=128 or type(context) is not int or not 1<=context<=128:
            raise ValueError("Invalid checkpoint dimensions")
        e,w,b=data["embeddings"],data["weights"],data["bias"]
        def finite(n):
            return type(n) in (float,int) and -1e6<=n<=1e6
        if any(not isinstance(m,list) or len(m)!=len(alphabet) or any(not isinstance(row,list) or len(row)!=dim or not all(finite(x) for x in row) for row in m) for m in (e,w)) or not isinstance(b,list) or len(b)!=len(alphabet) or not all(finite(x) for x in b):
            raise ValueError("Invalid checkpoint values")
        obj=cls(alphabet,dim,context)
        obj.e,obj.w,obj.b=e,w,b
        return obj

    def generate(self,text,tokens=110,temp=.7,seed=42):
        if not 1<=tokens<=240 or not .15<=temp<=2:
            raise ValueError("Generation options out of range")
        r=random.Random(seed); state=self.encode(text);output=[]
        blocked={self.index[START],self.index[UNKNOWN]}
        for _ in range(tokens):
            _,_,probs=self.forward(state)
            ranked=sorted((i for i in range(len(probs)) if i not in blocked),key=lambda i:probs[i],reverse=True)[:8]
            pick=r.choices(ranked,weights=[probs[i]**(1/temp) for i in ranked],k=1)[0]
            token=self.alphabet[pick]
            if token==STOP:
                break
            output.append(token);state.append(pick)
        return "".join(output)

def read_examples(path):
    rows=json.loads(path.read_text())
    if not isinstance(rows,list) or not rows or any(set(row)!={"prompt","reply"} for row in rows):
        raise ValueError("Expected authored prompt and reply records")
    return [f"User: {row['prompt']}\nNova: {row['reply']}"+STOP for row in rows]

def pairs(model, rows):
    data=[]
    for line in rows:
        ids=model.encode(line)
        data.extend((tuple(ids[max(0,i-model.context):i]),key) for i,key in enumerate(ids))
    return data

def evaluate(model,data):
    total=correct=0
    for seq,target in data:
        _,_,p=model.forward(seq)
        total-=math.log(max(p[target],1e-12))
        correct+=max(range(len(p)),key=p.__getitem__)==target
    return {"nll":round(total/len(data),5),"perplexity":round(math.exp(total/len(data)),4),
            "top1_accuracy":round(correct/len(data),4),"characters":len(data)}

def train(steps):
    base=Path(__file__).resolve().parent
    train_rows=read_examples(base/"data/train.json")
    eval_rows=read_examples(base/"data/holdout.json")
    alpha=[START,STOP,UNKNOWN]+sorted(set("".join(train_rows))-{START,STOP,UNKNOWN})
    model=Model(alpha); rng=random.Random(19)
    train_pairs=pairs(model,train_rows); eval_pairs=pairs(model,eval_rows)
    initial=evaluate(model,eval_pairs)
    for _ in range(steps):
        a,b=rng.choice(train_pairs);model.update(a,b,.065)
    metrics={"format":"v1","seed":19,"updates":steps,"training_records":len(train_rows),"holdout_records":len(eval_rows),
             "parameters":len(alpha)*(model.dim*2+1),"context_characters":model.context,
             "uniform_perplexity":len(alpha),"holdout_untrained":initial,
             "training_trained":evaluate(model,train_pairs),"holdout_trained":evaluate(model,eval_pairs)}
    return model,metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=9000)
    args=p.parse_args()
    if not 100<=args.steps<=30000:
        p.error("Choose 100 to 30000 steps")
    model,metrics=train(args.steps)
    base=Path(__file__).resolve().parent
    (base/"models").mkdir(exist_ok=True)
    (base/"models/astracore-nova-char.json").write_text(json.dumps(model.checkpoint(),ensure_ascii=False,separators=(",",":"))+"\n")
    (base/"models/metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))

if __name__=="__main__":
    main()
