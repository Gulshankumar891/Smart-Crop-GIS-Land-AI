"""Pure-Python CART Random Forest for the Smart Crop demo.
The training rows are synthetic, reproducible demonstration records—not measured field data.
"""
import math, random

FEATURE_NAMES = ["n","p","k","ph","temp","humidity","rainfall"]
# Approximate feature centres and spreads for demonstration only.
PROFILES = {
 "Rice":([90,42,40,6.2,27,82,190],[18,12,12,.5,4,9,35]),
 "Maize":([85,45,40,6.5,25,65,100],[20,15,14,.5,5,12,35]),
 "Wheat":([75,45,35,6.8,19,55,65],[18,12,12,.5,4,10,20]),
 "Mustard":([55,35,30,7.0,18,50,45],[15,10,10,.5,4,10,18]),
 "Sugarcane":([110,55,60,6.5,28,75,180],[20,14,16,.5,4,10,35]),
 "Cotton":([110,45,45,7.0,29,55,85],[20,14,15,.5,4,12,30]),
 "Chickpea":([35,55,25,7.0,20,45,55],[12,14,10,.5,4,10,20]),
 "Lentil":([30,50,25,6.8,18,48,50],[10,12,10,.5,3,9,18]),
 "Pigeon Peas":([25,50,25,6.5,26,55,90],[10,12,10,.5,4,12,30]),
 "Kidney Beans":([25,60,25,6.2,21,65,100],[10,14,10,.5,3,10,25]),
 "Mungbean":([25,45,25,6.5,28,60,75],[10,12,10,.5,4,12,25]),
 "Blackgram":([25,55,25,6.5,27,65,70],[10,12,10,.5,4,12,25]),
 "Moth Beans":([20,35,20,7.0,30,40,35],[8,10,8,.5,4,10,15]),
 "Coconut":([25,20,30,6.0,28,85,220],[10,8,10,.5,3,8,30]),
 "Papaya":([50,55,50,6.5,26,75,150],[15,14,14,.5,4,10,30]),
 "Orange":([20,15,20,6.5,24,65,100],[8,7,8,.5,4,10,25]),
 "Apple":([20,125,200,6.0,15,55,100],[8,18,25,.5,3,10,25]),
 "Grapes":([25,125,200,6.5,25,60,75],[8,18,25,.5,4,10,20]),
 "Banana":([100,75,50,6.2,27,80,180],[20,18,15,.5,4,8,30]),
 "Mango":([25,20,25,6.5,27,60,90],[10,8,10,.5,4,12,25]),
 "Watermelon":([100,10,50,6.5,27,55,50],[18,5,14,.5,4,10,20]),
 "Muskmelon":([100,15,50,6.5,28,50,40],[18,6,14,.5,4,10,18]),
 "Sorghum":([70,35,30,6.5,29,45,55],[16,10,10,.5,4,10,20]),
 "Barley":([65,35,30,7.0,18,45,45],[15,10,10,.5,4,10,18]),
 "Groundnut":([25,45,25,6.2,27,60,80],[10,12,10,.5,4,12,25]),
}

def make_demo_dataset(seed=42):
    rng = random.Random(seed)
    rows=[]
    # 22 baseline classes x 100 records = 2,200
    baseline = [name for name in PROFILES if name not in {"Wheat","Mustard","Sugarcane"}]
    for crop in baseline:
        centre, spread = PROFILES[crop]
        for _ in range(100):
            rows.append(([max(0,rng.gauss(c,s)) for c,s in zip(centre,spread)], crop))
    # 15 additional calibrated demo rows each for Wheat, Mustard, Sugarcane.
    for crop in ("Wheat","Mustard","Sugarcane"):
        centre, spread = PROFILES[crop]
        for _ in range(15):
            rows.append(([max(0,rng.gauss(c,s*.75)) for c,s in zip(centre,spread)], crop))
    rng.shuffle(rows)
    return rows

def gini(labels):
    n=len(labels)
    if not n: return 0
    counts={}
    for y in labels: counts[y]=counts.get(y,0)+1
    return 1-sum((v/n)**2 for v in counts.values())

def build_tree(rows, depth, rng, max_depth=12):
    labels=[y for _,y in rows]
    if depth>=max_depth or len(set(labels))==1 or len(rows)<8:
        return ("leaf", max(set(labels), key=labels.count))
    features=rng.sample(range(len(FEATURE_NAMES)), 2)
    best=None
    for f in features:
        vals=sorted(set(x[f] for x,_ in rows))
        if len(vals)<2: continue
        # deterministic sparse threshold search keeps pure-Python training light
        candidates=[(vals[i]+vals[i+1])/2 for i in range(0,len(vals)-1,max(1,len(vals)//12))]
        for t in candidates:
            left=[r for r in rows if r[0][f]<=t]
            right=[r for r in rows if r[0][f]>t]
            if not left or not right: continue
            score=(len(left)*gini([y for _,y in left])+len(right)*gini([y for _,y in right]))/len(rows)
            if best is None or score<best[0]: best=(score,f,t,left,right)
    if best is None: return ("leaf", max(set(labels),key=labels.count))
    _,f,t,left,right=best
    return ("node",f,t,build_tree(left,depth+1,rng,max_depth),build_tree(right,depth+1,rng,max_depth))

def train_forest(rows, n_trees=25, seed=42):
    rng=random.Random(seed)
    trees=[]
    for _ in range(n_trees):
        sample=[rows[rng.randrange(len(rows))] for __ in range(len(rows))]
        trees.append(build_tree(sample,0,rng))
    return {"trees":trees,"classes":sorted({y for _,y in rows}),"training_rows":len(rows)}

def tree_predict(tree, x):
    while tree[0]=="node":
        _,f,t,left,right=tree
        tree=left if x[f]<=t else right
    return tree[1]

def predict_crop(model, values):
    x=[float(values[k]) for k in FEATURE_NAMES]
    votes={}
    for tree in model["trees"]:
        label=tree_predict(tree,x)
        votes[label]=votes.get(label,0)+1
    crop=max(votes,key=votes.get)
    return crop, votes[crop]/len(model["trees"]), dict(sorted(votes.items(),key=lambda z:-z[1]))
