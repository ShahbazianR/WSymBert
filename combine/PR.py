import pandas as pd
import torch
from keybert import KeyBERT
from transformers import AutoModel, AutoTokenizer
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import ast
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import torch.nn as nn
import torch.optim as optim
import os

model_path = "/home/leili/Vul/majd/SymboliAI/NewCombineSbert/Combine_sbert/Combine_sbert/saved_sbert_PR/efederici_sentence-bert-base"
if not os.path.exists(model_path):
    model_path = "efederici/sentence-bert-base"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

#  GPUs
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

if torch.cuda.is_available():
    device = torch.device('cuda')  
    print(f'Using GPU: {torch.cuda.get_device_name(0)}')
else:
    device = torch.device('cpu')
    print('Using CPU')

print(f'Using device: {device}')

model.to(device)


kw_model = KeyBERT(model=model)


df = pd.read_csv("./Dataset/final.csv")

def extract_keywords(text):
    if isinstance(text, str):
        
        with torch.no_grad():
            keywords = kw_model.extract_keywords(text, keyphrase_ngram_range=(1, 1), stop_words=None, top_n=5)
        return [(kw[0], 1) for kw in keywords]  
    return []


def process_data(df):
    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for res in tqdm(executor.map(extract_keywords, df["text"]), total=len(df)):
            results.append(res)
    return results

df["keywords"] = process_data(df)


df.to_csv("keybert_PR_COMBINE.csv", index=False)




label_to_words = {
    "N": [
  "unauthenticated", "no authentication", "without login", "public access", "anonymous access", "public network", "no privileges required", "without credentials", "remote exploit", "open endpoint", "external attacker", "zero privileges", "no session needed", "no login required", "unrestricted access", "publicly exploitable", "network-accessible", "directly exploitable", "publicly available", "no user interaction",
  "no authorization", "no session", "externally accessible", "publicly exposed", "no credential required", "public resource", "without prior access", "guest", "unprotected", "unauthorized", "exposed", "reachable", "unsecured", "unverified", "bypass", "unrestricted", "freely", "independent", "public", "externally",
  "remote", "anonymous", "accessible", "unvalidated", "direct", "uncredentialed", "frontend", "outsider", "untrusted", "stateless", "gateway", "bypassed", "free", "entry", "uncontrolled", "discoverable", "unmonitored", "unfiltered", "openly", "borderless",
  "unlimited", "untracked", "endpoint", "Open", "external", "open", "world-readable", "world-writable", "non-authenticated", "non-credentialed", "non-privileged", "non-restricted", "non-verified", "non-secured", "non-protected", "network", "internet", "worldwide", "disclosed", "broadcast",
  "directly", "outside", "frontfacing", "openaccess", "nonauth", "nopassword", "noauth", "default", "mitm", "preauth", "none", "xss", "builtin", "hardcoded", "built-in", "hidden",
] ,


    "L": [
  "authenticated user", "regular user", "standard user", "basic user", "user privileges", "user-level privileges", "low privileges", "user credentials", "requires login", "basic access", "limited access", "normal user", "user rights", "privilege escalation", "elevate privileges", "logged-in user", "minimal privileges", "basic authentication", "restricted access", "common user",
  "user-level exploit", "low-level privileges", "basic account", "user session required", "non-admin user", "user-level access", "internal access", "authenticated session", "member", "limited", "internal", "standard", "employee", "staff", "worker", "authenticated", "verified", "user", "basic", "minimal",
  "login", "authorized", "restricted", "credentialed", "local", "identified", "subscriber", "participant", "registered", "validated", "resident", "insider", "regular", "typical", "account", "profile", "moderate", "intermediate", "ordinary", "essential",
  "permitted", "initiated", "enabled", "activated", "normal", "unprivileged", "guest", "user-level", "non-admin", "non-root", "non-system", "non-superuser", "non-privileged", "non-elevated", "non-authorized", "non-advanced", "session", "common", "lowlevel", "limiteduser",
  "simple", "active", "nonroot", "contributor", "associate", "recognized", "basicuser", "accepted", "standardized", "attendee", "enrolled", "viewer", "logged", "nonadmin", "users", "remote", "subaccount", "wordpress", "wpadmin", "samsung",
  "mobile", "signature", "installation", "firmware", "imei", "netgear", "readynas", "mattermost", "websocket", "kddi", "homespot", "jobcube", "cybozu", "office", "customapp", "line", "zoho", "pmp", "manageengine", "csrf",
  "garoon", "portlet", "multireport", "traversal", "addressbook", "bypass", "dos", "spoofed", "flash", "rbac",
],

        "H": [
  "admin privileges", "administrator privileges", "root privileges", "system privileges", "admin access", "system-level access", "high-level privileges", "admin rights", "requires admin", "administrator login", "root access required", "privileged user", "elevated rights", "advanced permissions", "privileged user account", "administrator authentication", "privileged account", "admin-level account", "requires admin login", "elevated access",
  "system administrator", "root access", "full admin rights", "high-privilege account", "privileged credentials", "superuser privileges", "requires privileged access", "administrator-level exploit", "admin-level authentication", "superuser", "kernel", "root", "system", "owner", "operator", "master", "controller", "privileged", "highest", "elevated",
  "trusted", "full", "manager", "chief", "supervisor", "director", "commander", "leader", "executive", "moderator", "maintainer", "governor", "administered", "overseer", "principal", "dominated", "authority", "configurator", "administrator", "escalated",
  "ruler", "head", "supervised", "rooted", "supreme", "Admin", "administrative", "sysadmin", "admin-level", "root-level", "system-level", "superuser-level", "privileged-level", "elevated-level", "trusted-level", "full-access", "admin", "sudo", "advanced", "privilege",
  "superadmin", "fullcontrol", "systemwide", "governance", "primary", "dominant", "main", "command", "oversight", "highlevel", "fullaccess", "administer", "privilegeescalation", "dominance", "registry", "config", "management", "critical",
]

}


def safe_eval(value):
    try:
        if isinstance(value, str):
            return ast.literal_eval(value)
        elif isinstance(value, list):
            return value
        else:
            print(f"Value is not a valid format: {value}")
            return []
    except Exception as e:
        print(f"Error evaluating value: {value}, Error: {e}")
        return []

def update_keywords(row):
    label = row['pr']
    target_words = label_to_words.get(label, [])

    keywords_list = safe_eval(row['keywords'])  

    updated_keywords = []
    for word, weight in keywords_list:
        if word in target_words:
            updated_keywords.append((word, 10))
        else:
            updated_keywords.append((word, weight))

    return updated_keywords


df['keywords'] = df['keywords'].fillna("[]")


df['updated_keywords'] = df.apply(update_keywords, axis=1)


print(df.head())
df.to_csv("W_keybert_PR_COMBINE.csv", index=False)



# model_path = "/home/leili/Vul/majd/SymboliAI/SBERT_COMBINE/NVD_SBERT/NVD_SBERT/saved_sbert_AV/efederici_sentence-bert-base"

# Label mapping
label2id = {'N': 0, 'L': 1, 'H':2}      ##################################
id2label = {v: k for k, v in label2id.items()}

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)
sbert_model = AutoModel.from_pretrained(model_path, trust_remote_code=True)





# Fix keywords column safely
def safe_convert_keywords(x):
    if isinstance(x, str):
        return x
    elif isinstance(x, (list, tuple)):
        return str(x)
    elif pd.isna(x) or x is None:
        return "[]"
    return "[]"

df['updated_keywords'] = df['updated_keywords'].apply(safe_convert_keywords)
df['label'] = df['pr'].map(label2id)              ###################################################################

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

class VulnerabilityDataset(Dataset):
    def __init__(self, dataframe, tokenizer):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df.loc[idx, 'text']
        keywords = eval(str(self.df.loc[idx, 'updated_keywords']))
        label = self.df.loc[idx, 'label']

        encoding = self.tokenizer(text, padding='max_length', truncation=True,
                                  max_length=128, return_tensors='pt')

        attention_weights = torch.ones(encoding['input_ids'].size(1))
        for kw, weight in keywords:
            kw_tokens = self.tokenizer.tokenize(kw)
            kw_token_ids = self.tokenizer.convert_tokens_to_ids(kw_tokens)
            for tok_id in kw_token_ids:
                positions = (encoding['input_ids'][0] == tok_id).nonzero(as_tuple=True)[0]
                attention_weight = min(1.0 + float(weight), 5.0)
                attention_weights[positions] = attention_weight

        return encoding['input_ids'].squeeze(0), attention_weights, torch.tensor(label)

train_dataset = VulnerabilityDataset(train_df, tokenizer)
val_dataset = VulnerabilityDataset(val_df, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

class WeightedAttentionClassifier(nn.Module):
    def __init__(self, sbert_model, num_labels=3):                                    ################################################
        super().__init__()
        self.sbert = sbert_model
        self.attention = nn.Linear(sbert_model.config.hidden_size, 1)
        self.classifier = nn.Linear(sbert_model.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_weights):
        outputs = self.sbert(input_ids)
        token_embeddings = outputs.last_hidden_state
        attn_scores = torch.softmax(self.attention(token_embeddings).squeeze(-1), dim=1)
        weighted_attn = (attn_scores * attention_weights).unsqueeze(-1)
        pooled_output = torch.sum(weighted_attn * token_embeddings, dim=1) / torch.sum(weighted_attn, dim=1)
        logits = self.classifier(pooled_output)
        return logits

model = WeightedAttentionClassifier(sbert_model).to(device)
optimizer = optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

epochs = 3#####################################################################
best_val_acc = 0

epoch_stats = []  

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for input_ids, attn_weights, labels in tqdm(train_loader):
        input_ids, attn_weights, labels = input_ids.to(device), attn_weights.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(input_ids, attn_weights)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    model.eval()
    val_preds, val_labels, val_loss = [], [], 0
    with torch.no_grad():
        for input_ids, attn_weights, labels in val_loader:
            input_ids, attn_weights, labels = input_ids.to(device), attn_weights.to(device), labels.to(device)
            outputs = model(input_ids, attn_weights)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    val_acc = accuracy_score(val_labels, val_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(val_labels, val_preds, average='weighted')

    
    epoch_stats.append({
        'epoch': epoch+1,
        'train_loss': avg_loss,
        'val_loss': val_loss,
        'val_accuracy': val_acc,
        'val_precision': precision,
        'val_recall': recall,
        'val_f1': f1
    })

    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_weighted_sbert_model_COMBINE_PR.pth")

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")

# save result 
epoch_df = pd.DataFrame(epoch_stats)
epoch_df.to_csv('epoch_results_COMBINE_PR.csv', index=False)

print(classification_report(val_labels, val_preds, target_names=['N', 'L', 'H']))        #######################################

val_results = val_df.reset_index(drop=True).copy()
val_results['true_label'] = [id2label[l] for l in val_labels]
val_results['predicted_label'] = [id2label[p] for p in val_preds]
val_results.to_csv('validation_predictions_full_COMBINE_PR.csv', index=False)

# save  model
model.sbert.save_pretrained('fine_tuned_weighted_sbert_COMBINE_PR')
tokenizer.save_pretrained('fine_tuned_weighted_sbert_COMBINE_PR')

