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

model_path = "/home/leili/Vul/majd/SymboliAI/NewCombineSbert/Combine_sbert/Combine_sbert/saved_sbert_I/efederici_sentence-bert-base"
if not os.path.exists(model_path):
    model_path = "efederici/sentence-bert-base"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

#  GPUs
os.environ['CUDA_VISIBLE_DEVICES'] = '7'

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


df.to_csv("keybert_I_COMBINE.csv", index=False)




label_to_words =  {


 "N": [
"view", "observe", "enumerate", "leak", "disclose", "list", "scan", "probe", "expose", "dump", "monitor", "inspect", "detect", "fingerprint", "collect", "trace", "retrieve", "obtain", "information", "ibm",
  "report", "kernel", "system", "qualcomm", "crash", "overflow", "snapdragon", "devices", "https", "fragmentation", "packets", "discovered", "ssl", "vulnerable", "host", "node", "memory", "android", "issue", "query",
  "path", "json", "identify", "note", "sending", "identifier", "from", "testtable", "vulnerabilityattack", "listing", "packet", "usb", "network", "reference", "using", "was", "pointer", "values", "reading", "versions",
  "xml", "consumer", "read", "access", "log", "url", "http", "input", "plugin", "file", "service", "site", "server", "remote", "client", "via", "with", "use", "used", "vulnerability",
  "data", "request", "parameter", "endpoint", "user", "users", "configuration", "web", "document", "headers", "email", "uses", "when", "explore", "tcp", "api", "snapshot", "version", "application", "value",
  "browser", "explorer", "audit", "disclosure", "discover", "download", "exposure", "extract", "fetch", "gain", "get", "record", "see", "unauthorized", "visible", "aacraid", "abbott", "abbreviated", "abnormal", "abnormally",
  "aborts", "absence", "absolute", "absolutely", "abuse", "accessor", "acknowledge", "activated", "admission", "advisor", "affecting", "alerts", "analyzed", "archived", "askpass", "assumes", "attendee", "auditor", "authorizations", "available",
  "averages", "avoidance", "background", "backup", "barrier", "cause", "denial", "attacker", "attackers", "bypass", "exfiltrate", "reflect", "investigate", "mirror", "nonpersistent", "reboot", "shutdown", "freeze", "hang", "null",
  "disconnect", "terminate", "DoS", "panic", "halt", "timeout", "loop", "resource", "performance", "restart", "availability", "consume", "highload", "deadlock", "unresponsive", "failure", "interruption", "delay", "instability", "slowdown",



        "information", "disclosure", "read", "obtain", "sensitive", "determine", "certificate", "error", "log", "session", "cookie", "stack", "trace", "debug", "plaintext", "unauthorized", "directory", "traversal", "bypass", "message",
  "leak", "display", "export", "memory", "access", "view", "file", "response", "exposure", "capture", "guess", "metadata", "header", "listing", "status", "identifier", "path", "discovered", "public", "debugging",
  "readme", "config", "version", "remote authenticated", "address", "url", "expose", "discover", "retrieve", "decrypt", "analyze", "intercept", "observe", "reveal", "list", "print", "parse", "extract", "dump", "disclose",
  "recover", "identify", "enumerate", "inspect", "report", "redirect", "include", "forward", "query", "resolve", "reference", "publish", "exfiltrate", "show", "lookup", "reflect", "crash", "overflow", "DoS", "hang",
  "lock", "loop", "denial", "freeze", "terminate", "consume", "shutdown", "fail", "fault", "exhaust", "halt", "interrupt", "NULL", "unhandled", "segfault", "block", "trigger", "reset", "panic", "disconnect",
  "interruption", "looping", "halted", "unavailable", "instability", "slowdown", "restart", "exception", "outage", "deadlock", "corruption", "abnormal", "resource", "infinite", "segmentation", "allocation", "consumption", "divide", "invalid", "assertion",
  "write", "dereferenceremember", "respond", "detect"



 
  
],
    "L": [


          
  "edit", "adjust", "rename", "display", "customize", "relabel", "tag", "preview", "show", "influence", "toggle", "reorder", "rearrange", "annotate", "embed", "xss", "style", "meta", "visual", "metadata",
  "crafted", "conduct", "form", "victim", "confidentiality", "intended", "page", "force", "related", "integrity", "interface", "platform", "firefox", "norton", "management", "protection", "header", "mask", "component", "manager",
  "java", "validation", "cookie", "post", "html", "content", "response", "link", "open", "console", "dashboard", "cross", "label", "javascript", "title", "viewer", "popup", "message", "section", "editor",
  "scripting", "pageview", "sharepoint", "virtual", "spoofing", "formdata", "panel", "appear", "click", "format", "interaction", "policy", "render", "ui", "accessible", "noncritical", "temporary", "limited", "profile", "transform",
  "text", "output", "alert", "feedback", "widget", "properly", "premium", "pp150", "player", "photo", "page", "menubook", "management", "java", "html", "hn", "functionality", "recruit", "related", "standard",
  "wisepoint", "vectors", "validator", "template", "struts", "social", "sharp", "scripting", "screen", "restrict", "falcon", "eva", "activex", "attacks", "aquos", "appleple", "apache", "animeter", "allows", "authenticated",
  "crafted", "cross", "spoofing", "clickjacking", "validate", "xss", "javascript", "output", "trusted", "reflected", "stored", "open", "context", "cross-site", "validation", "fields", "field", "token", "message", "logs",
  "ajax", "forms", "uri", "links", "scriptcode", "embed", "poll", "theme", "shortcode", "metadata", "form", "iframe", "preview", "support", "parameterized", "popup", "id", "name", "filename", "target",
  "encoding", "poc", "reflection", "templates", "header", "urlencoded", "textbox", "demo",



  "read", "disclosure", "expose", "exposed", "list", "listing", "path", "paths", "directory", "directories", "file", "files", "filename", "filenames", "enumerate", "log", "logs", "logfile", "url", "urls",
  "email", "emails", "username", "usernames", "info", "information", "metadata", "preview", "title", "debug", "stacktrace", "trace", "stat", "timestamp", "time", "location", "host", "ip", "referrer", "server",
  "system", "software", "version", "config", "configuration", "context", "message", "output", "response", "error", "exception", "details", "report", "xss", "inject", "html", "script", "scripts", "web", "cross",
  "site", "forgery", "csrf", "parameter", "parameters", "reflected", "stored", "admin", "panel", "interface", "body", "input", "cookie", "session", "settings", "redirect", "bypass", "leak", "identifier", "account",
  "accounts", "link", "links", "values", "render", "browser", "client", "page", "pages", "content", "description", "caption", "window", "plugin", "plugins", "popup", "iframe", "header", "headers", "tag",
  "markup", "post", "text", "quotes", "search", "login", "form", "forms", "field", "fields", "lists", "load", "tools", "open", "clickjacking", "spoof", "unspecified", "view", "access", "display",
  "exfiltrate", "referer", "identity", "javascript"




],
    "H": [
 "corrupt", "replace", "erase", "delete", "destroy", "tamper", "exploit", "escalate", "rewrite", "distort", "command", "compromise", "breach", "forge", "subvert", "sabotage", "reconfigure", "infect", "persist", "elevate",
  "root", "malform", "disable", "desync", "malicious", "rce", "implant", "damage", "wipe", "privileges", "buffer", "gain", "access", "file", "patch", "security", "impact", "code", "csrf", "execution",
  "google", "bug", "microsoft", "plugin", "used", "web", "mitm", "injection", "downloads", "binary", "vulnerability", "cve", "user", "users", "server", "request", "remote", "service", "authentication", "sensitive",
  "api", "site", "mobile", "via", "with", "oracle", "windows", "bypass", "password", "files", "write", "forgery", "firmware", "application", "software", "credentials", "authorization", "man", "mechanism", "passwords",
  "releases", "overwrite", "execute", "admin", "privilege", "privileged", "manipulation", "overflow", "kernel", "sql", "memory", "control", "crash", "system", "vulnerable", "leak", "configuration", "secure", "process", "reset",
  "stack", "race", "snapdragon", "qualcomm", "reference", "elevation", "spoof", "pointer", "attackers", "driver", "shutdown", "webshell", "php", "samsung", "manipulate", "upload", "filewrite", "drivers", "registry", "download",
  "payload", "accessed", "substitute", "redirector", "worm", "commandline", "update", "provider", "config", "trojan", "session", "proxy", "rootkit", "read", "inject", "escalation", "auth", "backdoor", "hack", "malware",
  "takeover", "aboutus", "abritrary", "absence", "abstractansibleinvocation", "abstractchosen", "abuse", "abused", "accelerate", "accellion", "accent", "accepted", "accessing", "accordion", "acknowledgment", "activating", "advisories", "afterload", "aggregation", "aliases",
  "allocates", "alphabetical", "alterable", "amended", "amending", "annotationmodify", "impersonate", "misuse", "alter", "hijack", "disrupt", "deserialization", "change", "affect", "violate", "downgrade", "fake", "override", "reassign", "mislead",
  "unauthorized", "upgrade", "deserialize", "attain", "redirect", "abarco", "abbreviated", "abbyy", "abiword", "absolute", "abusing", "acallow", "accesscontrol", "acquire", "adversaries", "administer", "administrator", "agentless", "aggressively", "alteration",
  "altered", "altering", "alternately", "amplified", "anonymize", "appending", "applicable", "arbitrary", "asroot", "commands", "persistent", "sandbox", "modify", "forged", "remoteexec", "setsecurity", "corruption", "modification", "violation", "redefine",
  "install", "improper", "untrusted", "unsanitized", "malformed", "deletion", "decrypt", "degrade", "crack", "break", "destruct", "leverage", "collapse", "seize", "subdue", "reprogram", "shell", "reconfiguration", "replacement", "factoryreset",
  "exfiltrate", "record", "snapshot", "reboot", "fakeauth", "spoofed", "confuse", "collision", "cracked", "backdoored", "man-in-the-middle", "overread", "rebind", "unvalidated", "misconfigured", "tampering", "IOAcceleratorFamily2", "IOHIDFamily", "IOKit", "syslog",
  "FontParser", "libxml2", "otool", "Profiles", "Reminders", "WebKit", "libc", "xmlStrncat", "xmlSAX2AttributeNs", "xmlFAParsePosCharGroup", "setgroups", "genkbd_commonioctl", "bhyve", "authenticate_post", "admission", "build", "passphrase", "certificate", "denial", "remotecode",
  "heap", "useafterfree", "CSP", "FileReader", "AtomicBaseIncDec", "graphite", "I420VideoFrame", "WebRTC", "libvpx", "nsScannerString", "PK11_ImportDERPrivateKeyInfoAndReturnKey", "unauthenticated", "directory", "XSS", "XML", "dnsRecord", "login", "hardcoded", "MDM", "SignatureOrSystem",
  "TrustZone", "DRMExtractor", "GenericSource", "BeanShell", "OpenSSL", "ASN1", "ldap", "auth.conf", "Samba", "ndrpull", "s390", "TIOCSTI", "libquicktime", "OkHttp", "Symbolic", "mediaserver", "nuplayer", "heapbased", "sqlite", "crossdomain",
  "Graphite", "libxslt", "SQLInjection", "Git", "SketchUp", "nodejs", "Google", "JavaScript", "Flash", "shadowDOM", "webkit", "ffmpeg", "gif", "informationdisclosure", "unauthorizedaccess", "SSL", "trustzonebypass", "unrestricted", "serialization", "signature",
  "mount", "sudo", "credential", "insecure",
 
 
   "execute", "arbitrary", "code", "remote", "root", "access", "privilege", "escalation",
    "authentication", "bypass", "read", "sensitive", "files", "denial", "service", "DoS",
    "unauthenticated", "command", "injection", "filesystem", "XSS", "SQLi", "XXE",
    "upload", "shell", "gain", "admin", "credential", "exploit", "control", "system",
    "malicious", "script", "overwrite", "escalate", "inject", "overwrite", "RCE", "impact",
    "unauthorized", "manipulate", "modify", "alter", "download", "steal", "capture", 
    "spoof", "overwrite", "install", "trojan", "worm", "virus", "vulnerable", "compromise",
    "hardcoded", "backdoor", "binary", "crash", "leak", "decryption", "decipher",
    "out-of-bounds", "overflow", "heap", "stack", "race", "corrupt", "unspecified"



  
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
    label = row['i']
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
df.to_csv("W_keybert_I_COMBINE.csv", index=False)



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
df['label'] = df['i'].map(label2id)              ###################################################################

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
        torch.save(model.state_dict(), "best_weighted_sbert_model_COMBINE_I.pth")

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")

# save result 
epoch_df = pd.DataFrame(epoch_stats)
epoch_df.to_csv('epoch_results_COMBINE_I.csv', index=False)

print(classification_report(val_labels, val_preds, target_names=['N', 'L', 'H']))        #######################################

val_results = val_df.reset_index(drop=True).copy()
val_results['true_label'] = [id2label[l] for l in val_labels]
val_results['predicted_label'] = [id2label[p] for p in val_preds]
val_results.to_csv('validation_predictions_full_COMBINE_I.csv', index=False)

# save  model
model.sbert.save_pretrained('fine_tuned_weighted_sbert_COMBINE_I')
tokenizer.save_pretrained('fine_tuned_weighted_sbert_COMBINE_I')

