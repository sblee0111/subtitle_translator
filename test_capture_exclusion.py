# -*- coding: utf-8 -*-
r"""WDA_EXCLUDEFROMCAPTURE가 mss(BitBlt) 캡처에서 작동하는지 검증.

빨간 창을 띄우고 캡처 제외 플래그를 건 뒤 화면을 캡처해서,
해당 위치 픽셀이 빨간색이 아니면 성공(제외 작동).
"""

import ctypes
import time
import tkinter as tk

import numpy as np
from mss import mss

ctypes.windll.shcore.SetProcessDpiAwareness(2)

WDA_EXCLUDEFROMCAPTURE = 0x00000011

root = tk.Tk()
root.overrideredirect(True)
root.attributes("-topmost", True)
root.configure(bg="red")
root.geometry("300x150+500+500")
root.update()

hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
print(f"SetWindowDisplayAffinity 호출 성공 여부: {bool(ok)}")

root.update()
time.sleep(1.0)

with mss() as sct:
    img = np.array(sct.grab({"left": 600, "top": 550, "width": 50, "height": 50}))

root.destroy()

b, g, r = img[:, :, 0].mean(), img[:, :, 1].mean(), img[:, :, 2].mean()
print(f"캡처된 픽셀 평균 BGR: ({b:.0f}, {g:.0f}, {r:.0f})")
is_red = r > 180 and g < 80 and b < 80
print("결과:", "실패 - 창이 캡처에 그대로 찍힘 (빨간색 감지)" if is_red
      else "성공 - 창이 캡처에서 제외됨")
