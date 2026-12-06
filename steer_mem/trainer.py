import torch
from .tracker import Tracker
from .objectives import optimize

class Trainer:
    """Derived full observed-prefix re-encoding. Explicit replay cost, never future QA."""
    def __init__(self,model,config,weights=None):
        self.model=model;self.config=config;self.weights=weights or {}
        self.optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001) if model.learned else None
        self.embeddings=[];self.claims=[];self.graphs=[];self.align_texts=[];self.labels=[];self.text_labels=[];self.trace=[]
    def observe(self,e,claim,graph,lagged_label,text_label,align_text=None):
        self.embeddings.append(e.detach().clone());self.claims.append(claim);self.graphs.append(None if graph is None else graph.detach().clone())
        self.align_texts.append((e if align_text is None else align_text).detach().clone())
        self.labels.append(lagged_label);self.text_labels.append(text_label)
    def train_refresh(self):
        if not self.embeddings:raise ValueError('No observed prefix')
        pairs=[(i,j) for i in range(len(self.claims)) for j in range(i) if self.claims[i] is not None and self.claims[i]==self.claims[j]]
        record={'identity_frozen':True}
        indices=[i for i,g in enumerate(self.graphs) if g is not None]
        if self.optimizer:
            record=optimize(self.model,self.optimizer,torch.stack(self.embeddings),self.weights,positive_pairs=pairs,
                labels=torch.tensor(self.labels),graph=torch.stack([self.graphs[i] for i in indices]) if indices else None,
                align_indices=indices,align_text=torch.stack([self.align_texts[i] for i in indices]) if indices else None,text_labels=torch.tensor(self.text_labels))
        tracker=Tracker(self.config)
        with torch.no_grad():
            for e in self.embeddings:tracker.update(self.model(e))
        record.update(reencoded_anchors=len(self.embeddings),matched_graph_anchors=len(indices),refresh='full_observed_prefix_replay',future_examples=0)
        self.trace.append(record);return tracker,record
