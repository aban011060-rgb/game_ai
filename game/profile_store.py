"""Per-user profile document. Never persist a plaintext API key."""
import base64
import ctypes as c
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from agents.commander import Profile, SLOTS

PROFILE_PATH = Path(os.environ.get("LOCALAPPDATA", Path.home()))/"TankDuel"/"models.json"


class Blob(c.Structure):
    _fields_ = [("size", c.c_uint32), ("data", c.c_void_p)]


def protect(data, binding, *, decrypt=False):
    if os.name != "nt":
        raise OSError("Windows DPAPI unavailable")
    crypt = c.WinDLL("crypt32", use_last_error=True)
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    ptr = c.POINTER(Blob)
    fn.argtypes = [ptr,c.c_void_p,ptr,c.c_void_p,c.c_void_p,c.c_uint32,ptr]
    fn.restype = c.c_int
    free = c.WinDLL("kernel32").LocalFree
    free.argtypes = [c.c_void_p]
    free.restype = c.c_void_p
    buf = c.create_string_buffer(data)
    extra = c.create_string_buffer(binding)
    source = Blob(len(data),c.addressof(buf))
    entropy = Blob(len(binding),c.addressof(extra))
    result = Blob()
    # Current user scope, CRYPTPROTECT_UI_FORBIDDEN. Bind keys to their endpoint.
    if not fn(c.byref(source),None,c.byref(entropy),None,None,1,c.byref(result)):
        raise c.WinError(c.get_last_error())
    try:
        return c.string_at(result.data,result.size)
    finally:
        free(result.data)


def save_profiles(path,profiles):
    rows = {}
    for slot in SLOTS:
        p = profiles.get(slot)
        encrypted = ""
        if p and p.key:
            if p.key in (p.endpoint,p.model):
                raise ValueError("密钥与公开字段相同")
            blob = protect(p.key.encode(),(slot+p.endpoint).encode())
            encrypted = base64.b64encode(blob).decode("ascii")
        rows[slot] = dict(endpoint=p.endpoint if p else "",model=p.model if p else "",
                          key_dpapi=encrypted)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",dir=path.parent,encoding="utf8",delete=False) as f:
        json.dump(dict(version=1,profiles=rows),f,ensure_ascii=False,indent=2)
    os.replace(f.name,path)


def load_profiles(path):
    if not path.exists():
        return {}, ""
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(doc,dict) or doc.get("version")!=1 or not isinstance(doc.get("profiles"),dict):
            raise ValueError
    except (OSError,ValueError):
        return {}, "无法读取 models.json，按 L 重新设置。"
    profiles, errors = {}, []
    for slot in SLOTS:
        try:
            row = doc["profiles"].get(slot,{})
            if not isinstance(row,dict):
                raise ValueError
            url,model,encrypted = [row.get(k,"").strip() for k in ("endpoint","model","key_dpapi")]
            if not (url or model or encrypted):
                continue
            key = ""
            if encrypted:
                key = protect(base64.b64decode(encrypted,validate=True),
                              (slot+url).encode(),decrypt=True).decode()
            profiles[slot] = Profile(url,model,key)
        except (OSError,ValueError,AttributeError,TypeError):
            errors.append(slot[-1])
    return profiles, ("模型 "+"、".join(errors)+" 配置或密钥无法读取，按 L 重新设置。" if errors else "")
