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

model_path = "/home/leili/Vul/majd/SymboliAI/NewCombineSbert/Combine_sbert/Combine_sbert/saved_sbert_UI/efederici_sentence-bert-base"
if not os.path.exists(model_path):
    model_path = "efederici/sentence-bert-base"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

#  GPUs
os.environ['CUDA_VISIBLE_DEVICES'] = '4'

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


df.to_csv("keybert_UI_COMBINE.csv", index=False)




label_to_words = {
  "N": [
  "automatic", "autonomous", "unauthenticated", "self-executing", "network", "remote", "rce", "remote code execution", "crafted request", "buffer overflow", "heap overflow", "memory corruption", "use-after-free", "race condition", "privilege escalation", "silent execution", "stealth", "forced execution", "no interaction", "no user action",
  "background", "invisible execution", "propagation", "worm", "zero-click", "drive-by", "passive", "network attack", "packet injection", "system-level", "kernel", "privilege", "heap corruption", "mitm without user", "exploitation", "brute force", "exploitable remotely", "local privilege", "unauthorized access", "self-trigger",
  "arbitrary code execution", "malformed packet", "crafted payload", "dll injection", "api exploitation", "remote function call", "stack overflow", "malicious traffic", "spoofing attack", "bypass authentication", "firewall evasion", "malicious shellcode", "data injection", "exploit chain", "protocol vulnerability", "session hijack", "security bypass", "token hijack", "credential theft", "malware propagation",
  "none", "automatically", "unattended", "direct", "directly", "networkbased", "remotebased", "passively", "passivemode", "selfpropagating", "selfspread", "startup", "boot", "packet", "packetbased", "exploit", "exploitable", "service", "request", "listening",
  "zerointeraction", "zeroaction", "zeroclick", "remoteexecution", "remoteexploitation", "backgroundexecution", "autolaunch", "autostart", "autoinject", "autoinstall", "networkattack", "networkvector", "wormable", "wormlike", "spontaneously", "instantly", "systemwide", "systemlevel", "nohuman", "nohumaninteraction",
  "nouser", "nouseraction", "nouserinput", "nointervention", "autoexploit", "autodeploy", "autotrigger", "triggeredremotely", "remoteactor", "remoteinit", "remotetrigger", "autoexecute", "autoexecution", "automaticexecution", "backgroundprocess", "backgroundservice", "backgroundthread", "networkservice", "networkport", "listeningport",
  "servermode", "serverbased", "serverside", "serversideattack", "noauthentication", "pushbased", "injection", "injectionpoint", "injectionvector", "directinjection", "directattack", "directexploit", "massscanning", "massinfection", "massattack", "clusterattack", "clusterinfection", "silent", "silentinfection", "silentexploit",
  "silentattack", "zeroauth", "noneeded", "norequired", "nointeraction", "behindthescenes", "stealthattack", "stealthmode", "stealthinfection", "crossnetwork", "crosssite", "crossdomain", "netfacing", "extranet", "headless", "headlessmode", "autopwn", "noninteractive", "zerotouch", "zerotouchattack",
  "unassisted", "idleexploitation", "idlemode", "silentrun", "automated", "autocompromise", "selflaunch", "selfexecute", "selfexecution", "selfactivated", "nonmanual", "nonui", "daemonattack", "daemonexploitation", "daemonservice", "autospawn", "autoschedule", "scheduled", "scheduledexecution", "scheduler",
  "shellelevation", "shellbased", "remoteinitiation", "remoteinvocation", "remotecall", "rpc", "rpcexploitation", "unmanned", "unsupervised", "forcedattack", "dos", "ddos", "denialofservice", "servicedenial", "rces", "remotecode", "noscreen", "headlessserver", "deviceless", "noninteractiveprompt",
  "zeroengagement", "zerotouchflow", "nonprompt", "nocli", "nomenu", "noscript", "triggermode", "triggerless", "npmauto", "autofuzz", "autobuild", "autoinjector", "autosploit", "autoyes", "automatedattack", "autobypass", "autopatch", "instaexploit", "selfoperate", "selfoperating",
  "onarrival", "onboot", "bouncycastle", "dsa", "ecdsa", "asn1", "signature", "timingattack", "dhies", "ecies", "ecbmode", "cbc", "paddingoracle", "ec", "ellipticcurve", "scalar", "sidechannel", "aesfastengine", "reveal", "dsakeypair",
  "publickey", "weakkey", "openssh", "sshd", "privilegeseparation", "authfile", "realloc", "preauth", "compression", "sharedmemory", "hvm", "singlestep", "emulation", "gainprivileges", "handles", "hyperv", "guest", "host", "kernelmode", "net",
  "framework", "xml", "bypass", "modified", "usb", "mass", "storage", "physically", "device", "csrss", "process", "tokens", "symbolic", "links", "hvci", "directx", "dxgkrnl", "cloud", "orchestrator", "tasks",
  "backend", "enumerate", "hmc", "power", "openpages", "pcomm", "cleartext", "controlcenter", "runmqsc", "webspheremq", "webreports", "mdm", "domino", "javaconsole", "was", "urbancode", "objects", "personalcommunications", "sametime", "jms",
  "classpath", "storagemanager", "plaintext", "deserialize", "sandbox", "gpfs", "setuid", "integration", "messagebroker", "micros", "c2", "kerneluek", "bash", "metacharacters", "hostname", "mysql", "mariadb", "dml", "ddl", "federated",
  "deploy", "agents", "root", "identity", "ftm", "cacheable", "ibm", "rational", "parser", "arbitrary", "registry", "appscan", "maximo", "shiprec", "itemselection", "guardium", "directory", "traversal", "assetmanagement", "tririga",
  "platform", "database", "jsp", "improper", "validation", "websphere", "tls", "mitm", "rest", "authorize", "credentials", "extraction", "bluemix", "liberty", "x509", "disable", "rqm", "oscommands", "builder", "messagesight",
  "adminconsole", "cookies", "sterling", "connectdirect", "unix", "defaultpermissions", "0664", "tm1", "buffer", "overflow", "admincenter", "parallel", "integrationbus", "tivoli", "endpoint", "manager", "pos", "myisam", "fts", "ps",
  "replication", "optimizer", "innodb", "confidentiality", "integrity", "availability", "unspecified", "vectors", "udm", "unconfined", "confined", "phablet", "setup_snappy_os_mounts", "ubuntu-core-launcher", "bind", "mounts", "snap", "apparmor", "accidentally", "widened",
  "compiled", "malicious", "webview", "unload", "handlers", "incognito", "browsercontext", "oxide", "netiq", "access", "governance", "suite", "loggedin", "escalate", "administrator", "supportconfig", "supportutils", "suse", "enterprise", "cryptographic",
  "attributes", "novell", "filr", "worldwritable", "vainit", "shell", "libvpx", "mediaserver", "paloalto", "panos", "root_reboot", "applegraphicspowermanagement", "diskimages", "iohidfamily", "iokit", "syslog", "nvidia", "untrusted", "itunes", "iofirewirefamily",
  "otool", "xcode", "codesigning", "timemachine", "nginx", "debian", "gentoo", "symlink", "errorlog", "pg_ctlcluster", "postgresql", "race", "junos", "op", "isc", "nxdomain", "openfire", "finesse", "hardcoded", "amp",
  "encoded", "prime", "collaboration", "staros", "asr", "multiuser", "ucs", "emulator", "heapbased", "libclimeta", "nxos", "nexus", "blank", "ip", "phones", "mountedfilesystem", "telepresence", "expressway", "owncloud", "filezilla",
  "unquoted", "grandstream", "wave", "ssl", "certificates", "nextgen-gallery", "xtrlock", "total-security", "searchpath", "olimometer", "appointment-booking-calendar", "search-everything", "gallery-photo-gallery", "woocommerce-store-toolkit", "ebook-download", "ssrf", "iesupport", "onelogin-saml-sso", "nopass", "advanced-ajax-page-loader",
  "wp-support-plus-responsive-ticket-system", "woocommerce-exporter", "xtremelocator", "zm-gallery", "zx-csv-upload", "postindexer", "sirv", "fs-shopping-cart", "neosense", "qquploader", "cysteme-finder", "mail-masta", "estatik", "wsecure", "real3d-flipbook-lite", "peepso-core", "membersonic", "newspaper", "ghostexport", "imdb-widget",
  "tevolution", "optinmonster", "wp-ultimate-exporter", "elegant", "themes", "bloom", "monarch", "wp-invoice", "wpi_user_id", "wpi_paypal", "wpi_interkassa", "wpi_twocheckout", "wpi_update_user_option", "jnr1010", "kunena", "dlink", "dcs-930l", "framebuffer", "genie", "shoplat",
  "akerun", "tokyostar", "kintone", "win32k", "podlove-podcasting-plugin-for-wordpress", "xxe", "malformed", "bigfix", "isim", "proximate", "xmpp", "downloads", "http", "swap", "authenticated", "validate", "stream", "metadata", "offbyone", "buffers",
  "permissions", "whitelisting", "execution", "oom", "lock", "prng", "sql", "chmod", "tty", "log", "hashes", "acl", "jsonapi", "cgi", "rotate", "api", "modsecurity", "multilang", "audit", "daemons",
  "scripts", "reassign", "weak", "fileprotect", "exposed", "outofbounds", "array", "bounds", "systemcall", "bootchain", "qsee", "memory", "exhaustion", "accesscontrol", "rng", "padding", "modulus", "rtic", "ddr", "exif",
  "wlan", "assert", "dereference", "cipher", "cfg", "microkernel", "dtr", "timing", "rach", "ipsecurity", "rekey", "qmi", "qcril", "dll", "application", "handle", "token", "library", "driver", "ambari",
  "sudo", "java_method", "listener", "ioctl", "hypervisor", "allocation", "socket", "environment", "cache", "gcm", "nonce", "mount", "chroot", "selinux", "debug", "pagemap", "read", "leak", "overwrite", "truncate",
  "misconfigure", "io", "descriptor", "proc", "tmp", "tz", "exfiltration", "init", "stat", "integer", "timeout", "mishandle", "mapi", "webdav", "logon", "useafterfree", "toctou", "crontab", "ntp", "debuggerd",
  "ciphersuite", "key", "configuration", "exposure", "cli", "regex", "jwt", "json", "cpanel", "firejail", "netgear", "juniper", "cisco", "exim", "ntpd", "overlayfs", "vmware","crafted",          "session",
        "heap",
        "query",
        "pointer"
],
  "R": [
"click", "clicking", "open", "opening", "download", "execute", "run", "install", "trigger", "enable", "input", "fill", "submit", "interact", "authorization", "confirmation", "consent", "pop-up", "prompt", "email",
  "attachment", "script execution", "browser interaction", "decoy", "fake website", "spoofing", "fake prompt", "social engineering", "phishing", "malware", "macro", "pdf exploit", "file execution", "manual execution", "web navigation", "embedded content", "interactive attack", "credential entry", "password theft", "session replay",
  "session hijack via user", "malicious form", "captcha bypass", "user approval", "file opening", "forced download", "login", "fake login", "credential stuffing", "authentication phishing", "fake software update", "user misdirection", "dns manipulation requiring user", "browser extension attack", "injected script requiring user", "email scam", "fake alert", "malicious app", "browser exploit", "forced authentication",
  "website interaction", "input validation bypass", "session-based exploit", "credential phishing", "user-initiated attack", "malicious pop-up", "spoofed message", "browser attack", "fake interface", "consent phishing", "mfa bypass requiring user", "required", "local", "users", "gain", "privileges", "via", "social", "engineering", "manual",
  "user", "victim", "trick", "confirm", "intervention", "interaction", "link", "linkclick", "emailbased", "lure", "lured", "lureclick", "manualaction", "manualsteps", "userinput", "useraction", "usertrigger", "userprompt", "requiredaction", "mandatory",
  "handshake", "pushbutton", "popup", "userconfirmation", "acceptance", "manualexecution", "manualoperation", "infiltration", "infiltrationclick", "infiltrationdownload", "userconsent", "forcedclick", "needed", "interactive", "userdriven", "userinitiated", "adminapproval", "userapproval", "userprivileges", "userlogin",
  "userpassword", "registration", "manualinstall", "manualupdate", "manualenable", "sharedlink", "sharedfile", "opener", "downloader", "userconsumption", "confirmdialog", "confirmbox", "dialogue", "typedinput", "typedcommand", "typedcredentials", "typeddata", "typedinfo", "typedparameter", "typedparams",
  "userconsentprompt", "userclick", "userexecution", "userlaunch", "softwareinstall", "softwareexecute", "manualpatch", "manualrun", "manualinteraction", "userenablement", "accept", "acceptanceprompt", "triggeredbyuser", "userdrivenexploit", "usertriggeredexploit", "userack", "signup", "plugininstall", "extensioninstall", "extensionenable",
  "userdownload", "userinstall", "userexecutionflow", "tap", "scroll", "hover", "pointer", "pointerpress", "rightclick", "doubleclick", "dragdrop", "drag", "drop", "fieldinput", "typetext", "enter", "usertap", "usertouch", "manipulate", "userchange",
  "checkbox", "radiobutton", "toggle", "swipe", "gesture", "pinch", "zoom", "dragging", "upload", "uploadfile", "uploading", "viewfile", "readfile", "reading", "print", "permissiongrant", "grant", "consenting", "approve", "approverequest",
  "credentialentry", "usertoken", "smartscreen", "mustclick", "mustexecute", "mustrun", "upgrade", "userupgrade", "manualupgrade", "manualstart", "manualtrigger", "presskey", "keypress", "tapgesture", "voicecommand", "voiceinteract", "voiceinput", "speechtotext", "consentdialog", "consentprompt",
  "license", "licenseagreement", "tosagreement", "stepbystep", "wizard", "clickwizard", "forceddownload", "forceopen", "forceclick", "forceexecute", "downgrade", "impersonate", "clientserver", "datastream", "storedxss", "marketing", "hostheader", "navigation", "session", "fixation",
  "pcsd", "cgihandler", "reflected", "iframe", "search_opensearch", "query", "gajim", "otr", "crossprotocol", "fillup", "decode", "gallery", "corega", "eccube", "uji-countdown", "wp-customer-reviews", "booking-calendar-contact-form", "formbuilder", "profile-builder", "universal-analytics",
  "wp-latest-posts", "add-from-server", "gallery-by-supsystic", "wassup", "widget", "stats", "wassupuri", "gnucommerce", "peters-login-redirect", "editing", "urls", "wp-polls", "poll", "bar", "copy-me", "copying", "nonpublic", "public", "multisite-post-duplicator", "wp-admin",
  "pagelines", "admin-post", "theme", "admin", "xss", "wordpress", "plugin", "file", "importing", "multiple", "internetexplorer", "ie", "sameorigin", "gdi32", "aslr", "office", "excel", "word", "powerpoint", "visio",
  "misparse", "font", "opentype", "referer", "skype", "umci", "webform", "ibmforms", "connections", "clickjacking", "lqe", "jazz", "crlf", "splitting", "weblogic", "peoplesoft", "gorouter", "cloudfoundry", "oauth", "approval",
  "jenkins", "tollgrade", "smartgrid", "vipr", "pivotal", "appsmanager", "imagemagick", "saml", "lcms", "libgd", "graphics", "heap", "qualcomm", "soundcodec", "videodriver", "usbdriver", "spoof", "redirect", "trojan", "document",
  "cognos", "maninthemiddle", "csrf", "android", "inject", "crafted", "website", "web", "html", "bypass", "outlook", "reader", "silverlight", "script", "url", "image", "track", "view", "webpart", "browser",
  "sharepoint", "urlclick", "hyperlink", "automation", "interface", "scripted", "explorer", "jscript", "vbscript", "mail", "pdf", "journal", "media", "viewer", "javascript", "form", "beswrpt", "notes", "field", "was",
  "portal", "connect", "redirected", "htmlview", "filter", "formsubmit", "mcl", "jnt", "read", "ajax", "flash", "log", "content", "request", "epub", "rest", "sanitize", "template", "urlinput", "post",
  "get", "access", "browserbased", "console", "dashboard", "render", "cookie", "parameter", "management", "value", "panel", "message", "js", "tag", "markup", "textarea", "timeline", "token", "host", "path"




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
    label = row['ui']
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
df.to_csv("W_keybert_UI_COMBINE.csv", index=False)



# model_path = "/home/leili/Vul/majd/SymboliAI/SBERT_COMBINE/NVD_SBERT/NVD_SBERT/saved_sbert_AV/efederici_sentence-bert-base"

# Label mapping
label2id = {'N': 0, 'R': 1}      ##################################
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
df['label'] = df['ui'].map(label2id)              ###################################################################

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
    def __init__(self, sbert_model, num_labels=2):                                    ################################################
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
        torch.save(model.state_dict(), "best_weighted_sbert_model_COMBINE_UI.pth")

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")

# save result 
epoch_df = pd.DataFrame(epoch_stats)
epoch_df.to_csv('epoch_results_COMBINE_UI.csv', index=False)

print(classification_report(val_labels, val_preds, target_names=['N', 'R']))        #######################################

val_results = val_df.reset_index(drop=True).copy()
val_results['true_label'] = [id2label[l] for l in val_labels]
val_results['predicted_label'] = [id2label[p] for p in val_preds]
val_results.to_csv('validation_predictions_full_COMBINE_UI.csv', index=False)

# save  model
model.sbert.save_pretrained('fine_tuned_weighted_sbert_COMBINE_UI')
tokenizer.save_pretrained('fine_tuned_weighted_sbert_COMBINE_UI')

