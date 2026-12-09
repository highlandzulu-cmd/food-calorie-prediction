"""Evaluate the guardrail: accept rate on real test foods vs reject rate on non-food images."""
import json, sys, os
import numpy as np, tensorflow as tf
from PIL import Image
from config import MODEL_PATH, TEST_DIR, IMG_SIZE
from ood_guard import OODGuard, feature_model

model = tf.keras.models.load_model(MODEL_PATH); fm = feature_model(model); g = OODGuard()

def run(batch):                         # batch: float32 (N,224,224,3) in 0-255
    f, p = fm(batch, training=False); return g.check(f.numpy(), p.numpy())

def to224(arrs):                        # arrays (N,h,w,3) uint8 -> resized float
    return np.stack([np.asarray(Image.fromarray(a).resize(IMG_SIZE, Image.BILINEAR), np.float32) for a in arrs])

# 1) real test foods
ds = tf.keras.utils.image_dataset_from_directory(TEST_DIR, image_size=IMG_SIZE, batch_size=64, label_mode="int", shuffle=False)
acc = []
for x, _ in ds: acc.append(run(x.numpy())[0])
acc = np.concatenate(acc); print(f"REAL FOOD test images accepted: {acc.mean()*100:.1f}% ({acc.sum()}/{len(acc)})")

# 2) the user's empty plate (+ flipped / cropped variants)
for p in sys.argv[1:]:
    im = Image.open(p).convert("RGB"); w, h = im.size
    variants = [im, im.transpose(Image.FLIP_LEFT_RIGHT), im.crop((w//6, h//6, w*5//6, h*5//6))]
    b = np.stack([np.asarray(v.resize(IMG_SIZE), np.float32) for v in variants]); ok, dist, why = run(b)
    print(f"{os.path.basename(p)}: accepted={ok.tolist()} dist={np.round(dist,0).tolist()} thr={g.threshold:.0f} {why[0]}")

# 3) CIFAR-100 non-food objects (upscaled, low quality) - includes plate/bowl/cup/table classes
(_, _), (xt, yt) = tf.keras.datasets.cifar100.load_data(label_mode="fine")
names = ['apple','aquarium_fish','baby','bear','beaver','bed','bee','beetle','bicycle','bottle','bowl','boy','bridge','bus','butterfly','camel','can','castle','caterpillar','cattle','chair','chimpanzee','clock','cloud','cockroach','couch','crab','crocodile','cup','dinosaur','dolphin','elephant','flatfish','forest','fox','girl','hamster','house','kangaroo','keyboard','lamp','lawn_mower','leopard','lion','lizard','lobster','man','maple_tree','motorcycle','mountain','mouse','mushroom','oak_tree','orange','orchid','otter','palm_tree','pear','pickup_truck','pine_tree','plain','plate','poppy','porcupine','possum','rabbit','raccoon','ray','road','rocket','rose','sea','seal','shark','shrew','skunk','skyscraper','snail','snake','spider','squirrel','streetcar','sunflower','sweet_pepper','table','tank','telephone','television','tiger','tractor','train','trout','tulip','turtle','wardrobe','whale','willow_tree','wolf','woman','worm']
rej = []
for i in range(0, 2000, 100):
    rej.append(~run(to224(xt[i:i+100]))[0])
sub = np.concatenate(rej); lab = yt[:2000, 0]
print(f"CIFAR-100 non-food (2000 imgs) rejected: {sub.mean()*100:.1f}%")
for c in ['plate','bowl','cup','table','bottle','can','apple','orange','sweet_pepper','mushroom','pear']:
    m = lab == names.index(c)
    if m.sum(): print(f"   {c:13s} rejected {sub[m].mean()*100:5.1f}%  (n={m.sum()})")
# 4) synthetic: noise, flat colours, gradient
rng = np.random.default_rng(0)
syn = np.concatenate([rng.uniform(0, 255, (8, 224, 224, 3)), np.stack([np.full((224, 224, 3), v, np.float32) for v in (0, 128, 255, 200)]),
                      np.stack([np.tile(np.linspace(0, 255, 224, dtype=np.float32)[None, :, None], (224, 1, 3))])]).astype(np.float32)
print(f"synthetic noise/flat/gradient rejected: {(~run(syn)[0]).mean()*100:.1f}% ({len(syn)} imgs)")
