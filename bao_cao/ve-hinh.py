"""Vẽ hai biểu đồ của báo cáo (TikZ) từ bảng kết quả gốc.

Chạy: python ve-hinh.py
Hình tín hiệu đọc hai bảng trong thư mục so-lieu, do gói W2N và W2R viết ra.
Số của hình theo số bit chép từ bảng tổng hợp của gói W2P. Chỉ cần thư viện chuẩn.
"""
import csv, statistics as st
from pathlib import Path

HERE = Path(__file__).parent
WHY = HERE / "so-lieu" / "tin-hieu-W2N.csv"  # Qwen3-4B, Mistral-7B
WHY_LLAMA = HERE / "so-lieu" / "tin-hieu-W2R.csv"  # Llama-SEA-LION-8B
GOC, CAM, XANH, LUOI = "5B6573", "D9580F", "1F6FD0", "black!15"
COLORS = f"\\definecolor{{goc}}{{HTML}}{{{GOC}}}\\definecolor{{cam}}{{HTML}}{{{CAM}}}\\definecolor{{xanh}}{{HTML}}{{{XANH}}}\n"


def vn(x, d=0):
    return f"{x:.{d}f}".replace(".", "{,}")


# ---------- Hình: tín hiệu còn giữ lại qua từng lớp ----------
rows = {}
for r in csv.DictReader(WHY.open(encoding="utf-8")):
    if r["left"] and r["factor"] in ("letters", "content"):
        rows.setdefault((r["model"], r["calibration"], r["factor"]), {}).setdefault(int(r["layer"]), []).append(100 * float(r["left"]))
for r in csv.DictReader(WHY_LLAMA.open(encoding="utf-8")):
    if r["left"] and r["factor"] in ("letters", "content"):
        rows.setdefault(("pubsealion", r["calibration"] + "@best", r["factor"]), {}).setdefault(int(r["layer"]), []).append(100 * float(r["left"]))
W, H, GAP = 110, 92, 41
out = ["\\begin{tikzpicture}[x=1pt,y=1pt,font=\\small]", COLORS]
for k, (m, ten, n) in enumerate((("pubqwen", "Qwen3-4B", 36), ("pubmistral", "Mistral-7B", 32), ("pubsealion", "Llama-SEA-LION-8B", 32))):
    x0 = k * (W + GAP)
    X = lambda l: x0 + (l - 1) / (n - 1) * W
    Y = lambda v: v / 100 * H
    for v in (0, 25, 50, 75, 100):
        out.append(f"\\draw[{LUOI},line width=0.4pt] ({x0},{Y(v):.2f}) -- ({x0+W},{Y(v):.2f});\\node[anchor=east,font=\\footnotesize] at ({x0-2},{Y(v):.2f}) {{{v}}};")
    for l in (1, 10, 20, 30, n) if n == 36 else (1, 10, 20, n):
        out.append(f"\\node[anchor=north,font=\\footnotesize] at ({X(l):.2f},-3) {{{l}}};")
    out.append(f"\\node[anchor=west,inner sep=0pt] at ({x0},{H+12}) {{\\textbf{{{ten}}}}};")
    out.append(f"\\node[anchor=north] at ({x0+W/2},-14) {{Lớp}};")
    for cal, mau in (("K012@best", "cam"), ("WIDE@best", "xanh")):
        for fac, net in (("content", "dash pattern=on 3pt off 2pt,line width=0.9pt"), ("letters", "line width=1.6pt")):
            pts = [(X(l), Y(st.mean(v))) for l, v in sorted(rows[m, cal, fac].items())]
            out.append(f"\\draw[{mau},{net}] " + " -- ".join(f"({a:.2f},{b:.2f})" for a, b in pts) + ";")
            if fac == "letters":
                a, b = pts[-1]
                val = st.mean(rows[m, cal, fac][n])
                out.append(f"\\fill[{mau}] ({a:.2f},{b:.2f}) circle (2.1pt);\\node[anchor=west,font=\\footnotesize] at ({a+1:.2f},{b:.2f}) {{{vn(val)}}};")
# chú giải
yy = -36
leg = (("cam", "line width=1.6pt", "Nhãn cố định, đổi chữ"), ("xanh", "line width=1.6pt", "Xáo nhãn, đổi chữ"),
       ("cam", "dash pattern=on 3pt off 2pt,line width=0.9pt", "Nhãn cố định, đổi nội dung"), ("xanh", "dash pattern=on 3pt off 2pt,line width=0.9pt", "Xáo nhãn, đổi nội dung"))
xs = (-14, 100, 196, 326)
for x, (mau, net, ten) in zip(xs, leg):
    out.append(f"\\draw[{mau},{net}] ({x},{yy}) -- ({x+15},{yy});\\node[anchor=west,font=\\footnotesize,inner sep=2pt] at ({x+15},{yy}) {{{ten}}};")
out.append("\\end{tikzpicture}")
(HERE / "hinh-tin-hieu.tex").write_text("\n".join(out), encoding="utf-8")

# ---------- Hình: số bit (Qwen3-4B, câu mẫu chỉ có câu cặp) ----------
# JointAcc với ký hiệu mới; lấy từ bảng W2P, xem ket_qua/README.md mục 3
co_dinh = {4: 54.8, 3: 48.8, 2: 0.0}
xao = {3: 52.6, 2: 48.2}
goc = 54.3
W, H = 176, 96
X = lambda b: {4: 22, 3: 88, 2: 154}[b]
Y = lambda v: v / 60 * H
o = ["\\begin{tikzpicture}[x=1pt,y=1pt,font=\\small]", COLORS]
o.append(f"\\node[anchor=west,inner sep=0pt] at (-16,{H+26}) {{JointAcc với ký hiệu mới (\\%)}};")
for v in (0, 20, 40, 60):
    o.append(f"\\draw[{LUOI},line width=0.4pt] (0,{Y(v):.2f}) -- ({W},{Y(v):.2f});\\node[anchor=east,font=\\footnotesize] at (-2,{Y(v):.2f}) {{{v}}};")
o.append(f"\\draw[goc,line width=0.8pt,dash pattern=on 3pt off 2pt] (0,{Y(goc):.2f}) -- ({W},{Y(goc):.2f});")
o.append(f"\\node[anchor=west,font=\\footnotesize,align=left,inner sep=2pt] at ({W},{Y(goc)+1:.2f}) {{Gốc\\\\{vn(goc,1)}}};")
for d, mau in ((co_dinh, "cam"), (xao, "xanh")):
    o.append(f"\\draw[{mau},line width=1.6pt] " + " -- ".join(f"({X(b)},{Y(v):.2f})" for b, v in d.items()) + ";")
    for b, v in d.items():
        o.append(f"\\fill[white] ({X(b)},{Y(v):.2f}) circle (3.2pt);\\fill[{mau}] ({X(b)},{Y(v):.2f}) circle (2.4pt);")
for b, v, pos, mau in ((4, 54.8, "below", "cam"), (3, 48.8, "below left", "cam"), (2, 0.0, "right", "cam"), (3, 52.6, "above", "xanh"), (2, 48.2, "below", "xanh")):
    o.append(f"\\node[{pos},font=\\footnotesize,inner sep=3.5pt] at ({X(b)},{Y(v):.2f}) {{{vn(v,1)}}};")
for b in (4, 3, 2):
    o.append(f"\\node[anchor=north] at ({X(b)},-3) {{{b} bit}};")
o.append(f"\\draw[cam,line width=1.6pt] (-14,{H+13}) -- (0,{H+13});\\node[anchor=west,font=\\footnotesize,inner sep=2pt] at (0,{H+13}) {{Nhãn cố định}};")
o.append(f"\\draw[xanh,line width=1.6pt] (70,{H+13}) -- (84,{H+13});\\node[anchor=west,font=\\footnotesize,inner sep=2pt] at (84,{H+13}) {{Xáo nhãn}};")
o.append("\\end{tikzpicture}")
(HERE / "hinh-so-bit.tex").write_text("\n".join(o), encoding="utf-8")
print("đã viết hinh-tin-hieu.tex, hinh-so-bit.tex")
