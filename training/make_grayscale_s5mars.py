# Grayscale control: mirror S5Mars images as gray replicated to 3 channels (local disk, not saved as output)
# and point the dataset root at the mirror; labels and every other entry are symlinked unchanged.
import concurrent.futures, glob, os
import cv2
src_root = open("/kaggle/working/s5mars_root_path.txt", encoding="utf-8").read().strip()
dst = "/tmp/S5Mars_gray"
os.makedirs(os.path.join(dst, "images"), exist_ok=True)
for e in os.listdir(src_root):
    if e != "images" and not os.path.exists(os.path.join(dst, e)):
        os.symlink(os.path.join(src_root, e), os.path.join(dst, e))
src_img = os.path.join(src_root, "images")
files = [p for p in glob.glob(os.path.join(src_img, "**", "*"), recursive=True) if os.path.isfile(p)]

def conv(p):
    q = os.path.join(dst, "images", os.path.relpath(p, src_img))
    if os.path.exists(q):
        return 1
    os.makedirs(os.path.dirname(q), exist_ok=True)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        os.symlink(p, q)
        return 0
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok = cv2.imwrite(q, cv2.merge([g, g, g]), [cv2.IMWRITE_JPEG_QUALITY, 100])
    assert ok, q
    return 1

with concurrent.futures.ThreadPoolExecutor(8) as ex:
    n = sum(ex.map(conv, files))
with open("/kaggle/working/s5mars_root_path.txt", "w", encoding="utf-8") as f:
    f.write(dst)
chk = cv2.imread(next(p for p in glob.glob(os.path.join(dst, "images", "**", "*.*"), recursive=True)))
assert chk is not None and (chk[..., 0] == chk[..., 1]).all() and (chk[..., 1] == chk[..., 2]).all()
print(f"Grayscale S5Mars mirror: {n} of {len(files)} images converted -> {dst}")
