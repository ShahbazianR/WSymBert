import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import torch.nn as nn
import pandas as pd
import ast
import numpy as np
import re
from collections import defaultdict
from transformers import AutoTokenizer, AutoModel
from captum.attr import IntegratedGradients
from captum.metrics import sensitivity_max
from scipy.stats import spearmanr
from numpy import trapz

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

#  GPUs
# os.environ['CUDA_VISIBLE_DEVICES'] = '7'

# if torch.cuda.is_available():
#     device = torch.device('cuda')  
#     print(f'Using GPU: {torch.cuda.get_device_name(0)}')
# else:
#     device = torch.device('cpu')
#     print('Using CPU')

# print(f'Using device: {device}')

device = "cuda" if torch.cuda.is_available() else "cpu"



def normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + 1e-12)

def compute_completeness(ae: torch.Tensor, f_x: float, f_b: float) -> float:
    # ae: [1, seq_len, hidden]
    total_attr = ae.sum(dim=(1,2)).item()
    return total_attr - (f_x - f_b)

def compute_infidelity(n_samples: int, noise_scale: float,
                       emb: torch.Tensor, ae: torch.Tensor,
                       get_prob_fn) -> float:
    # emb, ae: [1, seq_len, hidden]
    f_x = get_prob_fn(emb)
    ae_flat = ae.reshape(ae.size(0), -1)
    diffs = []
    for _ in range(n_samples):
        z = torch.randn_like(emb) * noise_scale
        dot = (z.reshape(z.size(0), -1) * ae_flat).sum(dim=1).item()
        f_x_z = get_prob_fn(emb - z)
        diffs.append((dot - (f_x - f_x_z)) ** 2)
    return float(np.mean(diffs))

def deletion_auc(attributions: np.ndarray, emb: torch.Tensor,
                 attention_mask: torch.Tensor, forward_fn,
                 target_class: int, steps: int = 50) -> float:
    idxs = np.argsort(-attributions)
    probs = []
    baseline = torch.zeros_like(emb)
    for k in np.linspace(0, len(attributions), steps+1, dtype=int):
        e = emb.clone()
        e[0, idxs[:k]] = baseline[0, idxs[:k]]
        with torch.no_grad():
            logits = forward_fn(e, attention_mask)
            probs.append(torch.softmax(logits, dim=1)[0, target_class].item())
    return trapz(probs, np.linspace(0,1,len(probs)))

def insertion_auc(attributions: np.ndarray, emb: torch.Tensor,
                 attention_mask: torch.Tensor, forward_fn,
                 target_class: int, steps: int = 50) -> float:
    idxs = np.argsort(-attributions)
    probs = []
    baseline = torch.zeros_like(emb)
    for k in np.linspace(0, len(attributions), steps+1, dtype=int):
        e = baseline.clone()
        e[0, idxs[:k]] = emb[0, idxs[:k]]
        with torch.no_grad():
            logits = forward_fn(e, attention_mask)
            probs.append(torch.softmax(logits, dim=1)[0, target_class].item())
    return trapz(probs, np.linspace(0,1,len(probs)))

# ——————————————————————————————————————————————————————
#
# ——————————————————————————————————————————————————————
# device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = r"D:\Italy\W_models\NEWSbert\saved_sbert_A\efederici_sentence-bert-base\fine_tuned_weighted_sbert"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
sbert     = AutoModel.from_pretrained(model_dir, trust_remote_code=True).to(device).eval()

class WeightedAttentionClassifier(nn.Module):
    def __init__(self, sbert_model, num_labels=1, seed=1234):
        super().__init__()
        self.sbert      = sbert_model
        self.attention  = nn.Linear(sbert_model.config.hidden_size, 1)
        self.classifier = nn.Linear(sbert_model.config.hidden_size, num_labels)
        torch.manual_seed(seed)
        nn.init.xavier_uniform_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        torch.manual_seed(seed)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attn_weights, attention_mask):
        hidden = self.sbert(input_ids, attention_mask=attention_mask).last_hidden_state
        scores = torch.softmax(self.attention(hidden).squeeze(-1), dim=-1)
        w      = (scores * attn_weights).unsqueeze(-1)
        pooled = (w * hidden).sum(dim=1) / w.sum(dim=1)
        return self.classifier(pooled)

model = WeightedAttentionClassifier(sbert).to(device).eval()

# ——————————————————————————————————————————————————————
# 
# ——————————————————————————————————————————————————————
def process_example(sentence: str, keywords: list[tuple[str, float]]):
    enc = tokenizer(
        sentence, padding="max_length", truncation=True,
        max_length=256, return_offsets_mapping=True,
        return_attention_mask=True, return_tensors="pt"
    )
    input_ids      = enc.input_ids.to(device)
    attention_mask = enc.attention_mask.to(device)
    offsets        = enc.offset_mapping[0].tolist()
    word_ids       = enc.word_ids(batch_index=0)

    # attention_weights 
    attn_weights = torch.ones_like(input_ids, dtype=torch.float, device=device)
    for kw, w in keywords:
        ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(kw))
        for tid in ids:
            for pos in (input_ids[0] == tid).nonzero(as_tuple=True)[0]:
                attn_weights[0, pos] = min(1.0 + float(w), 5.0)

    
    with torch.no_grad():
        logits     = model(input_ids, torch.ones_like(attn_weights), attention_mask)
        pred_class = logits.argmax(dim=1).item()

    
    emb_in            = sbert.embeddings(input_ids)
    baseline_emb_pad  = sbert.embeddings(torch.full_like(input_ids, tokenizer.pad_token_id))
    baseline_emb_one  = torch.ones_like(emb_in)
    baseline_attn_one = torch.ones_like(attn_weights)
    baseline_attn_mask= attention_mask.to(torch.float)

    def forward_both(e, aw):
        out    = sbert(inputs_embeds=e, attention_mask=attention_mask).last_hidden_state
        scores = torch.softmax(model.attention(out).squeeze(-1), dim=-1)
        w      = (scores * aw).unsqueeze(-1)
        pooled = (w * out).sum(dim=1) / w.sum(dim=1)
        return model.classifier(pooled)

    ig = IntegratedGradients(forward_both)

    modes = {
        'padEmb+maskAttn': (baseline_emb_pad,  baseline_attn_mask),
        'padEmb+oneAttn':  (baseline_emb_pad,  baseline_attn_one),
        'oneEmb+maskAttn': (baseline_emb_one,  baseline_attn_mask),
        'oneEmb+oneAttn':  (baseline_emb_one,  baseline_attn_one),
    }

    results = []
    for mode, (b_emb, b_attn) in modes.items():
        (attr_emb, attr_attn), delta = ig.attribute(
            inputs=(emb_in, attn_weights),
            baselines=(b_emb, b_attn),
            target=pred_class,
            n_steps=200,
            internal_batch_size=50,
            return_convergence_delta=True
        )
        
        emb_score  = attr_emb.sum(dim=-1).squeeze(0)
        attn_score = attr_attn.squeeze(0)
        emb_n = normalize_tensor(emb_score)
        att_n = normalize_tensor(attn_score)
        fused = (emb_n + att_n) / 2
        fused_arr = fused.detach().cpu().numpy()

        # probabilities
        def get_prob_fn(e):
            logits = forward_both(e, attn_weights)
            return torch.softmax(logits, dim=1)[0, pred_class].item()

        f_x = get_prob_fn(emb_in)
        f_b = get_prob_fn(b_emb)

        
        completeness    = compute_completeness(attr_emb, f_x, f_b)
        infidelity      = compute_infidelity(10, 0.1, emb_in, attr_emb, get_prob_fn)
        sensitivity_val = sensitivity_max(
            explanation_func=lambda inp: ig.attribute(
                inputs=inp, baselines=(b_emb, b_attn),
                target=pred_class, n_steps=50
            ),
            inputs=(emb_in, attn_weights),
            perturb_radius=0.1,
            n_perturb_samples=5,
            norm_ord=2,
            max_examples_per_batch=1
        ).item()
        del_auc = deletion_auc(fused_arr, emb_in, attention_mask, forward_both, pred_class)
        ins_auc = insertion_auc(fused_arr, emb_in, attention_mask, forward_both, pred_class)
        sanity  = spearmanr(fused_arr, np.random.rand(*fused_arr.shape)).correlation

        
        spans, agg = defaultdict(lambda: [1e9,0]), defaultdict(float)
        for i,wid in enumerate(word_ids):
            if wid is None: continue
            st,ed = offsets[i]
            spans[wid][0] = min(spans[wid][0], st)
            spans[wid][1] = max(spans[wid][1], ed)
            sc = fused[i].item()
            if sc>0: agg[wid]+=sc
        final = [(sentence[st:ed], tot) for wid,(st,ed) in spans.items() if (tot:=agg[wid])>0]
        final.sort(key=lambda x:x[1], reverse=True)

        # print(f"\n=== {mode} | delta={delta.item():.4f} ===")
        # for tok,val in final[:10]:
        #     print(f"{tok:>12s}    {val:.4f}")

        results.append({
            "text": sentence,
            "mode": mode,
            "delta": float(delta),
            "completeness": completeness,
            "infidelity": infidelity,
            "sensitivity_max": sensitivity_val,
            "deletion_auc": del_auc,
            "insertion_auc": ins_auc,
            "sanity_spearman": sanity,
        })

    return results

if __name__ == "__main__":
    csv_path = r"D:\Italy\W_models\NEWSbert\saved_sbert_A\efederici_sentence-bert-base\W_keybert_output.csv"
    # df = pd.read_csv(csv_path).head(2000)
    df = pd.read_csv(csv_path).sample(n=4, random_state=42)


    all_results = []
    for _, row in df.iterrows():
        all_results.extend(process_example(
            row["text"], ast.literal_eval(row["updated_keywords"])
        ))

    out_df = pd.DataFrame(all_results)
    # out_path = csv_path.replace(".csv", "_with_metrics.csv")
    out_df.to_csv("W_SBERT_METRIC_A_CAPTUM.csv", index=False)
    # print(f"[+] Saved metrics to {out_path}")
