"""Experimental generic image embedding, not a trained person-ReID model."""
import numpy as np
import cv2 as cv

class PlayerEmbedding:
    def __init__(self,device='cpu'):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        self.torch=torch; self.device=device
        self.model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.model.fc=torch.nn.Identity();self.model.eval().to(device)
    def describe(self,img,players):
        H,W=img.shape[:2]; crops=[]; ids=[]
        for i,p in enumerate(players):
            x,y,w,h=p['box']; crop=img[max(0,int(y)):min(H,int(y+h)),max(0,int(x)):min(W,int(x+w))]
            if crop.size<30:continue
            rgb=cv.cvtColor(cv.resize(crop,(128,256)),cv.COLOR_BGR2RGB);crops.append(rgb);ids.append(i)
        if not crops:return players
        t=self.torch; x=t.from_numpy(np.stack(crops)).permute(0,3,1,2).float()/255.;x=(x-t.tensor([.485,.456,.406])[None,:,None,None])/t.tensor([.229,.224,.225])[None,:,None,None]
        with t.inference_mode(): z=t.nn.functional.normalize(self.model(x.to(self.device)),dim=1).cpu().numpy()
        for i,v in zip(ids,z):players[i]['embedding']=v.tolist();players[i]['embeddingModel']='imagenet-resnet18-generic-v1'
        return players

class SportsPlayerEmbedding:
    def __init__(self,device='cpu'):
        from reid import ReIDModel
        self.model=ReIDModel.from_pretrained('osnet_x1_0_sportsmot',device=device)
    def describe(self,img,players):
        import supervision as sv
        if not players:return players
        boxes=np.array([[x,y,x+w,y+h] for x,y,w,h in [p['box'] for p in players]],dtype=np.float32)
        z=self.model.extract_embeddings(sv.Detections(xyxy=boxes),img)
        if z.shape!=(len(players),512) or not np.isfinite(z).all():raise ValueError('invalid OSNet embeddings')
        norms=np.linalg.norm(z,axis=1)
        if (norms<1e-8).any():raise ValueError('zero OSNet embedding')
        for p,v,n in zip(players,z,norms):p['sportsEmbedding']=(v/n).tolist();p['sportsEmbeddingModel']='osnet_x1_0_sportsmot'
        return players
