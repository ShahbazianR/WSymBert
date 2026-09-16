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

model_path = "/home/leili/Vul/majd/SymboliAI/NewCombineSbert/Combine_sbert/Combine_sbert/saved_sbert_C/efederici_sentence-bert-base"
if not os.path.exists(model_path):
    model_path = "efederici/sentence-bert-base"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

#  GPUs
os.environ['CUDA_VISIBLE_DEVICES'] = '6'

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


df.to_csv("keybert_C_COMBINE.csv", index=False)




label_to_words = {
  "L": [
  "partial", "metadata", "log", "view", "listing", "directory", "username", "trace", "incomplete", "preview", "minor", "disclosure", "browser", "unauthorized", "snippet", "cookie", "stacktrace", "error", "response", "exception",
  "cookies", "report", "reports", "configuration", "version", "versions", "id", "display", "list", "inspect", "referer", "timestamp", "parameters", "requests", "https", "filenames", "name", "scripting", "script", "logging",
  "traceback", "field", "reporting", "jvm", "info", "reflected", "auto", "input", "secureflag", "logout", "grant", "low", "visible", "insufficient", "fields", "jsp", "limited", "email", "fragment", "some",
  "hint", "userinfo", "attachment", "redirect", "clickjacking", "javascript", "referrer", "enumerate", "permission", "filename", "mime", "filetype", "aslr", "client", "echo", "link", "open", "page", "phishing", "portal",
  "readme", "reflection", "stored", "html", "readable", "reference", "help", "title", "ID", "password-reset", "stat", "IP", "software", "file-read", "plaintext-cookie", "accessible", "tooltip", "message", "domain", "weak",
  "predictable", "directory-traversal", "local-file", "endpoint", "server-variable", "printscreen", "order", "contact", "layout", "location", "filesystem", "detail", "value", "calendar", "course", "student", "obtain", "cross-site", "nonsecure", "iframe",
  "email-body", "console", "dir", "logs", "debug", "history", "config", "output", "index", "monitor", "document", "headers", "header", "cache", "variable", "environment", "host", "hostname", "source", "plaintext",
  "profile", "port", "public", "path", "request", "expose", "enumeration", "inclusion", "infoleak", "internal", "guess"
]
,
  "H":

[
  "execution", "sandbox", "crafted", "exploited", "exposure", "attack", "attacker", "remote", "allowing", "allows", "permissions", "privileges", "administrator", "elevation", "unauthenticated", "leaks", "retrieve", "downloaded", "exfiltration", "password",
  "credentials", "authorization", "key", "secret", "leaked", "tty", "exported", "registry", "print", "browse", "download", "unsecure", "recovery", "traversal", "root", "private", "sensitive", "pii", "system", "database",
  "mail", "sms", "cert", "hmac", "hash", "dumping", "unrestricted", "encoded", "decoded", "decrypted", "env", "executable", "command", "overwrite", "modify", "malware", "backdoor", "shell", "financial", "medical",
  "full", "all", "decrypt", "complete", "confidential", "critical", "authentication", "fullaccess", "unauthorized", "compromise", "export", "extract", "confidentiality", "attackers", "execute", "arbitrary", "code", "corruption", "mishandles", "reparse",
  "local", "dll", "loading", "directshow", "heap", "infopath", "office", "viewer", "font", "application", "library", "kernel", "driver", "graphics", "exploit", "useafterfree", "rpc", "journal", "media", "center",
  "chakra", "engine", "jscript", "vbscript", "exploitability", "embedded", "site", "pdf", "buffer", "overflow", "imaging", "component", "sql", "commands", "hijack", "os", "malicious", "upload", "trojan", "gps",
  "modem", "network", "telnetd", "dirlisting", "fixation", "handshake", "cipher", "cbc", "ecb", "padding", "oracle", "sqli", "unvalidated", "override", "pointer", "storage", "encrypted", "decode", "memorydump", "authheader",
  "wifi", "mac", "debuglog", "telnet", "include", "lfi", "ssrf", "unverified", "ftp", "unserialize", "privilege", "escalation", "certificates", "verification", "auth", "exposed", "passwords", "write", "cleartext", "spoof",
  "impersonate", "extraction", "backup", "agent", "restore", "impersonation", "shadow", "authorizationheaders", "overwritecheck", "variables", "mount", "tmpfs", "encryption", "saml", "sessionhijack", "localhost", "conditional", "typeconfusion", "delete", "android",
  "messages", "calllog", "accounts", "notification", "shareduserid", "rest", "api", "pin", "serial", "hardcoded", "overread", "cctv", "snapshot", "privileged", "improper", "tokenleak", "socket", "chown", "chmod", "content",
  "overrun", "csv", "metacharacters", "keys", "logger", "hashes", "plugin", "param", "post", "panel", "ghost", "webmail", "feed", "feeds", "ownership", "unencrypted", "namespace", "have", "blink", "same",
  "renderer", "after", "free", "serializedscriptvalue", "bindings", "pulse", "secure", "multiple", "ensure", "frames", "satisfy", "process", "addition", "origin", "policy", "related", "bindingsecurity", "domwindow", "extensions", "prevent",
  "fallback", "once", "garbage", "collection", "callback", "started", "transferarraybuffers", "webkit", "core", "certain", "array", "structures", "desktop", "installer", "below", "gain", "control", "manipulate", "reset", "misconfiguration",
  "misuse", "trustlet", "unlock", "unprotected", "intercept", "clone", "eavesdrop", "intercepted", "fake", "verify", "XSS", "CSRF", "SQLi", "steal", "authenticate", "unsigned", "race", "denial", "vulnerability", "random",
  "tokens", "underflow", "assert", "segfault", "crash", "validation", "function", "handle", "format", "incorrect", "leak", "infoleak", "dump", "disclosure", "identity", "memory", "token", "cookie", "credential", "usernames",
  "certificate", "sessionid", "authenticated", "file", "files", "session", "read", "record", "inclusion", "internal", "enumeration", "data", "url", "stack", "query", "injection", "access", "expose", "reveal", "xxe",
  "logfile", "plaintext", "admin", "bypass"
],
  "N": 
  [
  "none", "no", "harmless", "irrelevant", "benign", "unaffected", "safe", "readonly", "invisible", "unavailable", "placeholder", "neutral", "noncritical", "nonimpact", "junk", "nondisclosure", "nonexistent", "null", "empty", "disabled",
  "redundant", "filler", "unexploitable", "unusable", "debugless", "nonsensitive", "unaffecting", "nonissue", "unused", "uninformative", "ignored", "safeview", "unexposed", "dos", "service", "hang", "loop", "consume", "slowdown", "freeze",
  "degradation", "deadlock", "interruption", "unavailability", "performance", "queue", "daemon", "failure", "error", "drda", "redirect", "redirected", "csrftoken", "csrfreplay", "clickjacking", "forgery", "phishing", "open", "initiate", "pause",
  "disable", "terminate", "interfere", "impact", "outage", "routing", "loopback", "proxy", "halt", "halted", "block", "blockage", "queueing", "malformed", "slow", "delay", "down", "abort", "disconnect", "disconnecting",
  "infinite", "consumption", "blocking", "fail", "unresponsive", "resolve", "dns", "packet", "exception", "close", "connection", "exhaustion", "consuming", "truncate", "overflows", "interrupt", "restart", "lockout", "reboot", "kill",
  "spoofed", "timeout", "flood", "exceeded", "exceeding", "bogus", "bomb", "corrupt", "ping", "DoS", "stop", "inaccessible", "exhaust", "overload", "drain", "downtime", "bypass-authentication", "process-stop", "misparse", "retry",
  "NULL", "segmentation", "exceed", "drop", "stall", "invalid", "shutdown", "break", "dereference", "assertion", "instability", "coldstart", "looping", "fault", "unhandled", "exit", "cross", "miscalculate", "exfiltrate", "uninitialized",
  "man-in-the-middle", "redirects", "rewrite", "webview", "iframe", "wildcards", "whitelist", "openapi", "frameless", "metadata", "input", "blob", "snap", "attachment", "reminder", "handler", "link", "name", "open redirect", "content-spoofing",
  "information disclosure", "read arbitrary files", "access arbitrary web sites", "affect integrity", "affect confidentiality", "affect integrity and availability", "affect security feature", "enumerate", "displays inappropriate", "background images", "obtain information", "authentication bypass", "elevation of privilege", "misparses", "does not validate", "improper validation", "excessive authorization", "does not properly restrict", "certificate validation bypass", "read access",
  "list", "discovered", "visible", "detect", "incorrect permission", "does not use", "improper verification", "affect integrity via vectors", "crafted HTTP", "crafted URL", "crafted request", "crafted web site", "crafted proxy", "crafted XML", "crafted Accept header", "crafted font", "crafted data", "crafted input", "crafted cookie", "crafted file",
  "crafted application", "crafted RSS", "crafted subquery", "crafted app", "crafted password", "crafted platform app", "crafted token", "crafted web script", "crafted header", "crafted HTML", "crafted SQL", "crafted entity", "crafted image", "crafted style", "crafted javascript", "crafted MIME type", "crafted username", "crafted permissions", "crafted response", "crafted login",
  "crafted web page", "crafted extension", "crafted session", "crafted server", "crafted protocol", "crafted SOAP", "crafted command", "crafted injection", "crafted syntax", "crafted markup", "crafted path", "crafted parameter", "crafted HTTP request", "crafted payload", "crafted string", "crafted host", "crafted XML data", "crafted HTTP Accept header", "crafted proxy request", "crafted browser request",
  "crafted user input", "crafted JSON object", "crafted JavaScript", "crafted metadata", "crafted language display", "crafted name", "crafted filter", "crafted variable", "crafted entity reference", "crafted file request", "crafted values", "crafted MIME type cache", "crafted permission control", "crafted SSL handshake", "crafted login page", "crafted connection", "crafted EBCDIC ASN.1 data", "crafted selection", "over-read", "abuse",
  "misbehavior", "panic", "saturation", "depletion", "reject", "allocation", "bitcoin", "alert", "since", "page", "because", "other", "allocator", "cpu", "resources", "non", "deprecated", "affects", "uses", "codebase",
  "knots", "many", "altcoins", "final", "issue", "linux", "through", "does", "yield", "reload", "wedge", "spin", "downgrade", "mismatch", "collapse", "hangs", "stalls", "spike", "lockup", "choke",
  "spoofing", "csrf", "xss", "inject", "users", "user", "replay", "parameter", "intent", "entity", "object", "resource", "form", "check", "http", "ssl", "tls", "mitm", "request", "restricted",
  "view", "directory", "host", "config", "web", "insecure", "public", "display"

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
    label = row['c']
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
df.to_csv("W_keybert_C_COMBINE.csv", index=False)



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
df['label'] = df['c'].map(label2id)              ###################################################################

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
        torch.save(model.state_dict(), "best_weighted_sbert_model_COMBINE_C.pth")

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")

# save result 
epoch_df = pd.DataFrame(epoch_stats)
epoch_df.to_csv('epoch_results_COMBINE_C.csv', index=False)

print(classification_report(val_labels, val_preds, target_names=['N', 'L', 'H']))        #######################################

val_results = val_df.reset_index(drop=True).copy()
val_results['true_label'] = [id2label[l] for l in val_labels]
val_results['predicted_label'] = [id2label[p] for p in val_preds]
val_results.to_csv('validation_predictions_full_COMBINE_C.csv', index=False)

# save  model
model.sbert.save_pretrained('fine_tuned_weighted_sbert_COMBINE_C')
tokenizer.save_pretrained('fine_tuned_weighted_sbert_COMBINE_C')

