"""Optional appearance ranking; preserves the original candidate set."""
import cv2
import numpy as np

class Appearance:
    def __init__(self, weights, device="cpu"):
        import torch
        from ball_appearance_train import Encoder
        self.torch = torch
        self.device = device
        self.model = Encoder(9).to(device)
        self.model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        self.model.eval()

    def rank(self, candidates, frames):
        if not candidates:
            return candidates
        # Original training used BGR crops at 1500px working width.
        images = [cv2.resize(im, (1500, round(im.shape[0]*1500/im.shape[1])),
                             interpolation=cv2.INTER_AREA) for im in frames]
        h, w = images[1].shape[:2]
        patches = []
        for c in candidates:
            xy = ((c[0]+.5)*w/960-.5, (c[1]+.5)*h/540-.5)
            prev, cur, nxt = [cv2.getRectSubPix(im, (25,25), xy) for im in images]
            patches.append(np.concatenate((cur, cv2.absdiff(cur,prev), cv2.absdiff(cur,nxt)),axis=-1))
        x = np.asarray(patches,dtype=np.float32).transpose(0,3,1,2).copy()/255
        with self.torch.inference_mode():
            scores = self.model(self.torch.from_numpy(x).to(self.device))[0].sigmoid().cpu().numpy()
        # Soft weighting, not a hard rejection. Keep six-field legacy schema.
        result = []
        for c,p in zip(candidates,scores):
            q = list(c)
            q[-1] = round(q[-1]*(.25+.75*float(p)), 4)
            result.append(q)
        return sorted(result,key=lambda c:-c[-1])
