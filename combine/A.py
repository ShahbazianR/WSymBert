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

model_path = "/home/leili/Vul/majd/SymboliAI/NewCombineSbert/Combine_sbert/Combine_sbert/saved_sbert_A/efederici_sentence-bert-base"
if not os.path.exists(model_path):
    model_path = "efederici/sentence-bert-base"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

#  GPUs
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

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


df.to_csv("keybert_A_COMBINE.csv", index=False)




label_to_words = {
 
"N":[ "accessors", "ajax", "administrator", "activemq", "adaptive", "airwave", "accellion", "advantech", "activation", "addon", "action", "affecting", "activity", "alertwerks", "accesses", "accuenergy", "accept", "ability", "admin-ajax", "admin-font-editor",
  "aes", "aes-ni", "aes-gcm", "obtain", "sniff", "spoof", "enumerate", "discover", "verify", "audit", "list", "inspect", "fingerprint", "uninitialized", "history", "location", "snapshot", "content", "clipboard", "browser",
  "readonly", "informational", "spoofing", "reveal", "observe", "listing", "inspectable", "visible", "interface", "misconfiguration", "log", "print", "display", "preview", "embed", "tracking", "identifier", "traversal", "directory", "path",
  "host", "ssl", "http", "header", "logging", "response", "sandbox", "debug", "reconnaissance", "timing", "redirect", "iframe", "url", "prompt", "mobile", "proxy", "config", "rest", "guess", "memory layout",
  "heap layout", "side-channel", "user enumeration", "directory listing", "logs exposure", "unauthenticated read", "authentication leak", "internal urls", "session exposure", "ssl sniffing", "certificate spoofing", "password hash", "trace", "open redirect", "host header", "SSRF", "internal network scan", "reflected xss", "stored xss", "javascript injection",
  "cross-site", "openredirect", "clickjacking", "clickjack", "auth", "encryption", "profile", "console", "stylesheet", "unvalidated", "scripting", "validation", "variable", "tls", "manifest", "window", "DOM", "flash", "media", "popup",
  "dialog", "render", "trusted", "chrome", "firefox", "overlay", "spoofed", "phishing", "favicon", "cache", "sessionid", "form", "postmessage", "referer", "css", "referrer", "cookiejar", "toolbar", "tooltip", "html5",
  "webview", "ui", "pruning", "json", "gallery", "carddav", "control panel", "mod", "user panel", "template", "path disclosure", "ssrf", "style import", "filename", "error message", "stack trace", "log pollution", "confirmation form", "read-only", "share",
  "dav", "restore", "copy", "unshare", "content spoofing", "xml entity", "xxe", "reset form", "session token", "installation path", "user creation", "username", "control character", "formmail", "log files", "filename guessing", "json hijacking", "vcard", "dav endpoint", "error trace",
  "browser execution", "attachment", "log download", "stacktrace", "browser context", "web interface", "input escaping", "html injection", "error response", "login panel", "unaffected", "noimpact", "harmless", "nonfatal", "infoleak", "insecure", "configuration", "static", "comment", "client",
  "frontend", "rendering", "override", "search", "results", "explorer", "identified", "mdm", "phpmyadmin", "discloses", "infosphere", "master", "management", "qradar", "microsoft", "internet", "front", "end", "vulnerable", "discovered",
  "UI", "checking", "missing", "improper", "bounds", "message", "decode", "length", "invalid", "field", "structure", "pointer", "value", "parser", "incorrect", "type", "macro", "null", "dereference", "exception",
  "abort", "assert", "xml", "monitor", "metainfo", "leakage", "confirm", "logs", "export", "explore", "mirror", "hash", "replay", "manipulate", "jwt", "ssid", "feature", "privilege", "API", "call",
  "registry", "cvss", "attacks", "arbitrary", "contract", "attackers", "successful", "cve", "accessible", "confidentiality", "versions", "network", "unspecified", "authenticated", "vectors", "allow", "crafted", "token", "compromise", "integrity",
  "smart", "implementation", "set", "supported", "overflow", "exploitable", "score", "impacts", "ethereum", "enterprise", "subcomponent", "integer", "owner", "balance", "minttoken", "easily", "peoplesoft", "earlier", "sensitive", "vector",
  "cisco", "exploit", "version", "java", "delete", "aka", "flexcube", "hospitality", "bypass", "interaction", "insert", "related", "affect", "banking", "suite", "privileged", "require", "manager", "php", "impact",
  "through", "the", "same", "origin", "policy", "via", "elevation", "graphics", "device", "vista", "and", "gold", "aslr", "protection", "mechanismcode", "human", "person", "kernel", "webpart", "crafted request",
  "xss", "web script", "html", "icon data", "information disclosure", "process memory", "spoof signatures", "signature validation", "xml documents", "security feature bypass", "same origin policy", "content injection", "disclosure", "expose", "read", "unauthenticated", "information", "error", "reflected", "stored",
  "certificate", "identify", "leak", "reflect","browser", "disclosure", "enumeration", "information", "leak", "path", "reflected", "sensitive", "stored", "disclose", "information", "exposure", "leak", "read", "view",  "unauthorized access", "obtain", "logs", "details", "session"




"browser",
    "cross-site scripting",
    "debug",
    "disclosure",
    "display",
    "error message",
    "exposure",
    "information",
    "leak",
    "reflected",
    "trace",
      
      



],



    "H": [
  "execution", "execute", "arbitrary", "remote-code", "remote", "code", "mount", "gain privileges", "elevation", "elevation of privilege", "dll loading", "crafted application", "heap", "corruption", "heap corruption", "bypass", "security bypass", "establish sessions", "mapi", "directshow",
  "vulnerability", "exploit", "win32k", "reparse", "sandbox", "misuse", "load", "escalate", "privilege escalation", "establish", "misconfigured", "memory corruption", "crash", "halt", "shutdown", "freeze", "terminate", "unavailable", "inaccessible", "exhaustion",
  "panic", "deadlock", "restart", "reboot", "interruption", "loop", "lockup", "drop", "blackout", "destruction", "hang", "disconnect", "saturation", "denial", "dos", "consume", "disable", "kill", "break", "brick",
  "wipe", "block", "persistent", "irrecoverable", "requirement", "instability", "nocrash", "flood", "mishandles", "crafted", "unresponsive", "mismanage", "mishandle", "unhandled", "file-execution", "overwrite", "attackers", "kernel", "exceed", "fail",
  "deserialization", "serialization", "malformed", "infinite", "looping", "bruteforce", "bogus", "recursion", "uncontrolled", "trigger", "miscalculation", "abuse", "misbehavior", "delay", "drain", "looped", "starvation", "locking", "overload", "corrupt",
  "overflowed", "stall", "interrupt", "reject", "burnout", "bomb", "clog", "repeated", "deplete", "exhaust", "DoS", "inject", "php", "inclusion", "parameter", "adding", "admin", "piwigo", "authenticated", "administrators",
  "conduct", "attacks", "tab", "android", "trango", "closed", "gigalynx", "giga", "ftp", "components", "cleartext", "gigaplus", "built", "apexplus", "apexorion", "apexlynx", "apex", "account", "gigaorion", "confidential",
  "decrypt", "plaintext", "steal", "exfiltrate", "credential", "password", "token", "certificate", "key", "dump", "intercept", "snoop", "extraction", "exfiltration", "reflection", "readable", "extract", "passwords", "dumped", "decrypts",
  "private", "sensitive", "secret", "database", "identity", "escalation", "compromise", "injecting", "overwritten", "intercepted", "query", "sql", "view", "retrieve", "RCE", "unspecified", "control", "download", "zip", "resource",
  "network", "HTTP", "MITM", "man-in-the-middle", "swap", "replace", "payload", "SQLi", "XSS", "session", "cookie", "unrestricted", "SNMP", "authorization", "metadata", "enumeration", "guessable", "usernames", "SSL", "CSRF",
  "direct", "unquoted", "TELNET", "brute", "reuse", "SAML", "XXE", "AllowRoot", "login", "root", "hardcoded", "predictable", "hijacking", "csrf", "impersonate", "reset", "sniffing", "outage", "flap", "congestion",
  "storm", "slowdown", "segfault", "versions", "cve", "buffer", "discovered", "cause", "prior", "version", "allow", "snapdragon", "using", "pointer", "linux", "vulnerable", "device", "null", "request", "firefox",
  "use", "msm", "bounds", "aka", "dereference", "microsoft", "releases", "validation", "lead", "command", "software", "series", "mobile", "potentially", "based", "firmware", "affects", "interface", "process", "value",
  "caf", "privilege", "contains", "management", "http", "xml", "driver", "related", "console", "through", "and", "obtain", "via", "vectors", "guardium", "before", "manager", "virtual", "appliance", "administrator",
  "monitor", "accessible", "accessing", "accept-language", "addresses", "allocator", "amstar", "affect", "alter", "apparently", "actions", "answerflow", "adoptifneeded", "a83t", "acc", "aci", "adamvr-geoip-lite", "adups", "aee43e5714cd8b697355ec3bf83eefee176d3fc3", "accesscontroller",
  "assume", "denial of service", "radius authentication outage", "arbitrary code execution", "execute arbitrary code", "font parsing", "crafted opentype font", "guest os", "host os", "hyper-v", "service",  "crash", "denial of service", "unavailable", "memory corruption", 
    "buffer overflow", "execute arbitrary code", "rce", "privilege escalation", "elevation","arbitrary", "buffer", "code", "crash", "denial", "elevation", "execution", "exploit", "freeze", "hang", "overflow", "privilege", "remote", "service"



"arbitrary code",
    "consumption",
    "crash",
    "denial of service",
    "dos",
    "execute",
    "hang",
    "kernel",
    "memory corruption",
    "overwrite",
    "rce",
    "reboot",
    "remote code",
  



],

  "L": [  # Low – Minor performance impact
        "slowdown", "degradation", "latency", "delay", "partial",
        "interruption", "hiccup", "limit", "consume", "resource",
        "temporary", "fluctuation", "pause", "hang", "spike",
        "overload", "throttle", "congestion", "starvation", "timeout",
        "exhaustion", "queue", "bottleneck", "fallback", "loop",
        "retry", "block", "recovery", "drop", "overflow",
        "freeze", "skip", "fragmentation", "retryable"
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
    label = row['a']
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
df.to_csv("W_keybert_A_COMBINE.csv", index=False)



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
df['label'] = df['a'].map(label2id)              ###################################################################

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
        torch.save(model.state_dict(), "best_weighted_sbert_model_COMBINE_A.pth")

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")

# save result 
epoch_df = pd.DataFrame(epoch_stats)
epoch_df.to_csv('epoch_results_COMBINE_A.csv', index=False)

print(classification_report(val_labels, val_preds, target_names=['N', 'L', 'H']))        #######################################

val_results = val_df.reset_index(drop=True).copy()
val_results['true_label'] = [id2label[l] for l in val_labels]
val_results['predicted_label'] = [id2label[p] for p in val_preds]
val_results.to_csv('validation_predictions_full_COMBINE_A.csv', index=False)

# save  model
model.sbert.save_pretrained('fine_tuned_weighted_sbert_COMBINE_A')
tokenizer.save_pretrained('fine_tuned_weighted_sbert_COMBINE_A')

