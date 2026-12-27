"""Profile editor rendered by pygame, without a second GUI event loop."""
import pygame as pg
from agents.commander import Profile, SLOTS
from .art import ACCENT, BG, EDGE, INK, MUTED, ORANGE, PANEL, TEAMS, TEXT, box, label


def clipboard():
    import sys
    if sys.platform == "win32":
        import ctypes as c
        user, kernel = c.windll.user32, c.windll.kernel32
        user.GetClipboardData.restype = c.c_void_p
        kernel.GlobalLock.restype = c.c_void_p
        if not user.OpenClipboard(None):
            return ""
        try:
            handle = c.c_void_p(user.GetClipboardData(13))
            ptr = kernel.GlobalLock(handle) if handle else None
            if ptr:
                try:
                    return c.wstring_at(ptr)
                finally:
                    kernel.GlobalUnlock(handle)
            return ""
        finally:
            user.CloseClipboard()
    pg.scrap.init()
    return (pg.scrap.get(pg.SCRAP_TEXT) or b"").decode("utf8","ignore").strip("\x00")


class Settings:
    def __init__(self,current):
        self.values = [getattr(current.get(slot),k,"") for slot in SLOTS for k in ("endpoint","model","key")]
        self.endpoints = self.values[::3]
        self.key_edited = [False,False]
        self.index = 0
        self.selected = True
        self.error = ""
        self.fields = [pg.Rect(205,183+235*(i//3)+51*(i%3),735,40) for i in range(6)]
        self.save = pg.Rect(698,706,270,54)
        self.cancel = pg.Rect(72,706,155,54)

    def submit(self):
        result = {}
        for i,slot in enumerate(SLOTS):
            values = [v.strip() for v in self.values[3*i:3*i+3]]
            if any(values):
                if values[0]!=self.endpoints[i] and values[2] and not self.key_edited[i]:
                    self.error = f"模型 {slot[-1]} 的接口地址已变更，请重新粘贴或清空密钥。"
                    return None
                try:
                    result[slot] = Profile(*values)
                except ValueError:
                    self.error = f"模型 {slot[-1]} 请检查模型 ID 和完整地址，远程接口须为 HTTPS，密钥单独填写。"
                    return None
        return result

    def handle(self,e,mouse):
        if e.type==pg.MOUSEBUTTONDOWN and e.button==1:
            if self.save.collidepoint(mouse):
                return self.submit()
            if self.cancel.collidepoint(mouse):
                return False
            for i,rect in enumerate(self.fields):
                if rect.collidepoint(mouse):
                    self.index,self.selected = i,True
            return
        if e.type!=pg.KEYDOWN:
            return
        k = e.key
        ctrl = getattr(e,"mod",0)&pg.KMOD_CTRL
        if k==pg.K_ESCAPE:
            return False
        if k in (pg.K_RETURN,pg.K_KP_ENTER):
            return self.submit()
        if k==pg.K_TAB:
            self.index = (self.index+(-1 if e.mod&pg.KMOD_SHIFT else 1))%6
            self.selected = True
            return
        i = self.index
        if ctrl and k==pg.K_a:
            self.selected = True
            return
        if k in (pg.K_BACKSPACE,pg.K_DELETE):
            self.values[i] = "" if self.selected or k==pg.K_DELETE else self.values[i][:-1]
        else:
            if ctrl and k==pg.K_v:
                try:
                    text = clipboard().strip()
                except Exception:
                    text = ""
                if not text:
                    self.error = "未读取到文本，请复制后重试"
                    return
            else:
                text = "" if ctrl else getattr(e,"unicode","")
            if not text or not text.isprintable():
                return
            self.values[i] = (("" if self.selected else self.values[i])+text)[:2048]
        if i%3==2:
            self.key_edited[i//3] = True
        self.selected = False
        self.error = ""

    def draw(self,s):
        s.fill(BG)
        label(s,"大模型驾驶",(72,39),29,TEXT,bold=True)
        label(s,"Ctrl+V 粘贴替换，Tab 切换，Delete 清空。密钥由 Windows 加密保存，启动时自动读取。",(72,90),16,MUTED)
        for j in range(2):
            y = 134+j*235
            box(s,(72,y,896,214),PANEL,EDGE,12)
            label(s,"模型 "+("A","B")[j],(97,y+11),19,TEAMS[j],bold=True)
        for i,rect in enumerate(self.fields):
            label(s,("接口地址","模型 ID","API 密钥")[i%3],(98,rect.centery),16,TEXT,"midleft")
            active = self.index==i
            box(s,rect,"#1d3948" if active and self.selected else BG,ACCENT if active else EDGE)
            value = self.values[i]
            if value and i%3==2:
                value = "*"*min(32,len(value))
            hint = ("https://.../v1/chat/completions","服务商提供的模型名称","本机免认证服务可留空")[i%3]
            s.set_clip(rect.inflate(-16,0))
            label(s,value[-72:] or hint,(rect.x+10,rect.centery),16,TEXT if value else MUTED,"midleft")
            s.set_clip(None)
        label(s,"可只填一组。开局后发送游戏状态，每辆车每局最多 18 次请求，可能产生费用。",(72,607),17,MUTED)
        label(s,self.error or "首条指令到达后开始战斗。连接失败可返回修改。",(72,650),17,ORANGE if self.error else TEXT)
        for rect,text,c in [(self.cancel,"取消   Esc",PANEL),(self.save,"保存并返回   Enter",ACCENT)]:
            box(s,rect,c,EDGE)
            label(s,text,rect.center,18,INK if c==ACCENT else TEXT,"center",True)
