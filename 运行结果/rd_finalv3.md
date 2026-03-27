D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam02\.venv\Scripts\python.exe D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam02\trainfinal.py
======================================================================
🚀 开始消融实验: final
======================================================================

⚠️  当前实验需要使用 wiou 损失!
请确保 loss.py 中的修改如下:
   ----------------------------------------

按回车键确认已修改loss.py...

📦 加载模型: YOLOv8n-fianl (改进版)

======================================================================
⏰ 开始训练...
======================================================================

New https://pypi.org/project/ultralytics/8.4.21 available 😃 Update with 'pip install -U ultralytics'
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
engine\trainer: task=detect, mode=train, model=yolov8n-cbam.yaml, data=traffic_sign.yaml, epochs=100, time=None, patience=50, batch=16, imgsz=640, save=True, save_period=-1, cache=False, device=0, workers=4, project=runs/ablation/0309cbamv5, name=cbam, exist_ok=False, pretrained=True, optimizer=auto, verbose=True, seed=0, deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=10, resume=False, amp=True, fraction=1.0, profile=False, freeze=None, multi_scale=False, overlap_mask=True, mask_ratio=4, dropout=0.0, val=True, split=val, save_json=False, save_hybrid=False, conf=None, iou=0.7, max_det=300, half=False, dnn=False, plots=True, source=None, vid_stride=1, stream_buffer=False, visualize=False, augment=False, agnostic_nms=False, classes=None, retina_masks=False, embed=None, show=False, save_frames=False, save_txt=False, save_conf=False, save_crop=False, show_labels=True, show_conf=True, show_boxes=True, line_width=None, format=torchscript, keras=False, optimize=False, int8=False, dynamic=False, simplify=False, opset=None, workspace=4, nms=False, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, box=7.5, cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, label_smoothing=0.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0, auto_augment=randaugment, erasing=0.4, crop_fraction=1.0, cfg=None, tracker=botsort.yaml, save_dir=runs\ablation\0309cbamv5\cbam

                   from  n    params  module                                       arguments                     
0                  -1  1       464  ultralytics.nn.modules.conv.Conv             [3, 16, 3, 2]                 
1                  -1  1      4672  ultralytics.nn.modules.conv.Conv             [16, 32, 3, 2]                
2                  -1  1      7360  ultralytics.nn.modules.block.C2f             [32, 32, 1, True]             
3                  -1  1     18560  ultralytics.nn.modules.conv.Conv             [32, 64, 3, 2]                
4                  -1  2     49664  ultralytics.nn.modules.block.C2f             [64, 64, 2, True]             
5                  -1  1     73984  ultralytics.nn.modules.conv.Conv             [64, 128, 3, 2]               
6                  -1  2    197632  ultralytics.nn.modules.block.C2f             [128, 128, 2, True]           
7                  -1  1    295424  ultralytics.nn.modules.conv.Conv             [128, 256, 3, 2]              
8                  -1  1    460288  ultralytics.nn.modules.block.C2f             [256, 256, 1, True]           
9                  -1  1    164608  ultralytics.nn.modules.block.SPPF            [256, 256, 5]                 
10                  -1  1     65890  ultralytics.nn.modules.conv.CBAM             [256]                         
11                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
12             [-1, 6]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
13                  -1  1    148224  ultralytics.nn.modules.block.C2f             [384, 128, 1]                 
14                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
15             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
16                  -1  1     37248  ultralytics.nn.modules.block.C2f             [192, 64, 1]                  
17                  -1  1     36992  ultralytics.nn.modules.conv.Conv             [64, 64, 3, 2]                
18            [-1, 13]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
19                  -1  1    123648  ultralytics.nn.modules.block.C2f             [192, 128, 1]                 
20                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
21            [-1, 10]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
22                  -1  1    493056  ultralytics.nn.modules.block.C2f             [384, 256, 1]                 
23        [16, 19, 22]  1    754237  ultralytics.nn.modules.head.Detect           [15, [64, 128, 256]]          
YOLOv8n-cbam summary: 233 layers, 3079663 parameters, 3079647 gradients, 8.3 GFLOPs

Freezing layer 'model.23.dfl.conv.weight'
AMP: running Automatic Mixed Precision (AMP) checks with YOLOv8n...
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam02\yolo19resource\ultralytics\utils\checks.py:639: FutureWarning: `torch.cuda.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('cuda', args...)` instead.
with torch.cuda.amp.autocast(True):
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam02\yolo19resource\ultralytics\engine\trainer.py:271: FutureWarning: `torch.cuda.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('cuda', args...)` instead.
self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
AMP: checks passed ✅
train: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam02\datasets\mineset\train\labels.cache... 3530 images, 3 backgrounds, 0 corrupt: 100%|██████████| 3530/3530 [00:00<?, ?it/s]
val: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam02\datasets\mineset\valid\labels.cache... 801 images, 0 backgrounds, 0 corrupt: 100%|██████████| 801/801 [00:00<?, ?it/s]
Plotting labels to runs\ablation\0309cbamv5\cbam\labels.jpg...
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically...
optimizer: AdamW(lr=0.000526, momentum=0.9) with parameter groups 57 weight(decay=0.0), 66 weight(decay=0.0005), 64 bias(decay=0.0)
Image sizes 640 train, 640 val
Using 4 dataloader workers
Logging results to runs\ablation\0309cbamv5\cbam
Starting training for 100 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/100      2.21G      2.627      5.273      4.099         31        640: 100%|██████████| 221/221 [01:09<00:00,  3.16it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.12it/s]
                   all        801        944      0.596     0.0655     0.0232    0.00678
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
2/100      2.32G      2.043      4.321      3.025         18        640: 100%|██████████| 221/221 [01:05<00:00,  3.39it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.16it/s]
all        801        944      0.249      0.243     0.0906     0.0529

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      3/100      2.31G      1.318      3.399      2.151         21        640: 100%|██████████| 221/221 [01:01<00:00,  3.60it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.15it/s]
                   all        801        944      0.179      0.412      0.169      0.119
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
4/100      2.34G     0.9731      2.817      1.733         18        640: 100%|██████████| 221/221 [01:14<00:00,  2.97it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.188      0.518      0.187      0.137
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
5/100      2.36G     0.8251      2.441      1.544         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.65it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.30it/s]
all        801        944       0.28      0.492      0.217      0.162

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      6/100      2.32G     0.7463      2.214      1.442         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.17it/s]
                   all        801        944      0.308      0.484      0.255      0.185
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
7/100      2.24G     0.6943      2.053      1.394         24        640: 100%|██████████| 221/221 [01:10<00:00,  3.13it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.55it/s]
all        801        944      0.352      0.451      0.304      0.233
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
8/100      2.34G     0.6336       1.93      1.339         16        640: 100%|██████████| 221/221 [00:58<00:00,  3.78it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.62it/s]
all        801        944      0.292      0.474       0.34      0.265

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      9/100      2.32G     0.6113       1.85      1.302         22        640: 100%|██████████| 221/221 [01:21<00:00,  2.72it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.56it/s]
                   all        801        944      0.305      0.531      0.356      0.283

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     10/100       2.3G     0.5839       1.76      1.279         21        640: 100%|██████████| 221/221 [01:06<00:00,  3.32it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
                   all        801        944      0.355      0.516      0.409      0.325

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     11/100      2.24G     0.5645       1.68      1.262         23        640: 100%|██████████| 221/221 [01:08<00:00,  3.21it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.32it/s]
                   all        801        944      0.385      0.574       0.47      0.379
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
12/100      2.34G     0.5325      1.617      1.238         26        640: 100%|██████████| 221/221 [01:04<00:00,  3.41it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
all        801        944      0.453      0.568       0.55      0.448

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     13/100      2.32G     0.5331      1.539      1.229         22        640: 100%|██████████| 221/221 [01:01<00:00,  3.59it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.26it/s]
                   all        801        944        0.6      0.539      0.593      0.487

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     14/100      2.32G     0.5105       1.47      1.209         18        640: 100%|██████████| 221/221 [01:42<00:00,  2.16it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:21<00:00,  1.19it/s]
                   all        801        944      0.607      0.616      0.661      0.545
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
15/100      2.25G     0.5075      1.415      1.206         18        640: 100%|██████████| 221/221 [01:24<00:00,  2.61it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944      0.739      0.605      0.708      0.577
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
16/100      2.33G     0.4843      1.334      1.182         22        640: 100%|██████████| 221/221 [01:10<00:00,  3.12it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.788      0.609      0.708      0.592

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     17/100      2.33G     0.4816      1.272      1.175         20        640: 100%|██████████| 221/221 [01:02<00:00,  3.53it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
                   all        801        944      0.719      0.656       0.73      0.602
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
18/100      2.33G      0.469      1.249      1.176         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.727      0.711      0.758      0.632
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
19/100      2.36G      0.455      1.189      1.157         22        640: 100%|██████████| 221/221 [01:02<00:00,  3.54it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.32it/s]
all        801        944      0.708       0.69      0.739      0.615
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
20/100      2.32G     0.4598      1.171      1.149         22        640: 100%|██████████| 221/221 [01:01<00:00,  3.57it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.783      0.684      0.774       0.64

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     21/100      2.33G     0.4479      1.124      1.139         22        640: 100%|██████████| 221/221 [01:04<00:00,  3.42it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.14it/s]
                   all        801        944      0.788      0.738      0.799       0.67

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     22/100      2.33G     0.4317      1.107       1.13         22        640: 100%|██████████| 221/221 [01:01<00:00,  3.60it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.22it/s]
                   all        801        944      0.787      0.737      0.795      0.666
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
23/100      2.34G     0.4277      1.077      1.125         19        640: 100%|██████████| 221/221 [01:02<00:00,  3.54it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.755      0.751      0.786      0.655

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     24/100      2.33G     0.4304       1.06      1.121         27        640: 100%|██████████| 221/221 [01:03<00:00,  3.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.14it/s]
                   all        801        944      0.829      0.752      0.826      0.694
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
25/100      2.31G     0.4251      1.039      1.114         19        640: 100%|██████████| 221/221 [01:02<00:00,  3.56it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
all        801        944      0.881       0.75      0.845      0.709

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     26/100      2.33G     0.4119      1.025      1.112         25        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.25it/s]
                   all        801        944      0.898      0.763      0.858      0.722
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
27/100      2.34G      0.409          1      1.098         23        640: 100%|██████████| 221/221 [01:01<00:00,  3.59it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.14it/s]
all        801        944       0.87      0.769      0.852      0.716

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     28/100      2.34G     0.4118     0.9967      1.103         28        640: 100%|██████████| 221/221 [01:01<00:00,  3.61it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
                   all        801        944      0.859      0.774      0.863      0.725
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
29/100      2.31G     0.4024     0.9645      1.094         30        640: 100%|██████████| 221/221 [01:00<00:00,  3.64it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.31it/s]
all        801        944      0.846      0.774      0.865      0.725

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     30/100      2.33G     0.4032     0.9578      1.102         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.58it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.14it/s]
                   all        801        944      0.867      0.756      0.846      0.708

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     31/100      2.34G      0.399     0.9589      1.097         21        640: 100%|██████████| 221/221 [01:01<00:00,  3.58it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.41it/s]
                   all        801        944      0.901      0.798      0.881      0.741

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     32/100      2.33G     0.3861     0.9185      1.089         25        640: 100%|██████████| 221/221 [00:59<00:00,  3.69it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
                   all        801        944      0.875      0.803       0.88       0.75
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
33/100      2.33G     0.3864     0.9156      1.086         30        640: 100%|██████████| 221/221 [01:00<00:00,  3.65it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.887      0.806      0.888      0.746

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     34/100      2.31G     0.3819     0.8957      1.082         18        640: 100%|██████████| 221/221 [01:01<00:00,  3.60it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
                   all        801        944      0.896      0.804      0.889      0.747

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     35/100      2.34G     0.3731     0.8742      1.075         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.66it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.34it/s]
                   all        801        944      0.916      0.816      0.896      0.754

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     36/100      2.32G      0.369     0.8729      1.069         13        640: 100%|██████████| 221/221 [01:00<00:00,  3.68it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
                   all        801        944      0.929       0.78       0.89      0.754

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     37/100      2.33G     0.3765     0.8445      1.071         25        640: 100%|██████████| 221/221 [01:00<00:00,  3.65it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
                   all        801        944      0.877      0.839      0.902      0.767
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
38/100      2.33G     0.3671     0.8401      1.063         20        640: 100%|██████████| 221/221 [00:55<00:00,  3.97it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.68it/s]
all        801        944      0.914      0.822      0.901      0.762
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
39/100      2.34G      0.364     0.8518      1.069         25        640: 100%|██████████| 221/221 [00:55<00:00,  4.01it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.72it/s]
all        801        944      0.903      0.828      0.902      0.759

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     40/100      2.32G       0.36     0.8326       1.06         26        640: 100%|██████████| 221/221 [00:56<00:00,  3.93it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.70it/s]
                   all        801        944      0.915      0.824      0.905      0.766
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
41/100      2.33G     0.3548     0.8087      1.057         22        640: 100%|██████████| 221/221 [00:55<00:00,  3.95it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.55it/s]
all        801        944      0.907      0.845      0.914      0.774
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
42/100      2.33G     0.3484     0.8206      1.055         26        640: 100%|██████████| 221/221 [00:58<00:00,  3.79it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.52it/s]
all        801        944      0.893      0.843      0.909      0.771

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     43/100      2.33G     0.3542      0.809      1.063         25        640: 100%|██████████| 221/221 [00:54<00:00,  4.04it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.67it/s]
                   all        801        944      0.922      0.845      0.919      0.777
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
44/100      2.32G     0.3442      0.796      1.056         24        640: 100%|██████████| 221/221 [00:55<00:00,  3.98it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.903      0.862      0.921       0.78

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     45/100      2.33G     0.3559     0.7994      1.056         21        640: 100%|██████████| 221/221 [00:57<00:00,  3.83it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.70it/s]
                   all        801        944      0.926      0.847      0.924      0.782
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
46/100      2.33G     0.3407     0.7865      1.048         27        640: 100%|██████████| 221/221 [01:02<00:00,  3.55it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.47it/s]
all        801        944      0.932       0.83      0.916       0.78

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     47/100      2.31G     0.3498     0.7746      1.048         24        640: 100%|██████████| 221/221 [00:57<00:00,  3.85it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.45it/s]
                   all        801        944       0.94      0.847      0.926      0.786

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     48/100      2.31G     0.3397     0.7667      1.048         21        640: 100%|██████████| 221/221 [01:19<00:00,  2.77it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:08<00:00,  2.90it/s]
                   all        801        944      0.943      0.838      0.918       0.78

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     49/100      2.32G     0.3418     0.7572      1.047         25        640: 100%|██████████| 221/221 [00:56<00:00,  3.91it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.40it/s]
                   all        801        944      0.947      0.835      0.917       0.78

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     50/100      2.34G     0.3401     0.7567      1.048         19        640: 100%|██████████| 221/221 [00:56<00:00,  3.90it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.68it/s]
                   all        801        944      0.912      0.864      0.924      0.787

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     51/100      2.34G     0.3366     0.7437      1.038         22        640: 100%|██████████| 221/221 [00:55<00:00,  3.96it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
                   all        801        944       0.93      0.853      0.925      0.787

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     52/100      2.32G     0.3293     0.7257      1.035         23        640: 100%|██████████| 221/221 [00:58<00:00,  3.76it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.40it/s]
                   all        801        944      0.944      0.844      0.926      0.785

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     53/100      2.33G     0.3239     0.7371      1.035         18        640: 100%|██████████| 221/221 [01:02<00:00,  3.54it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
                   all        801        944      0.931      0.854       0.93       0.79
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
54/100      2.33G     0.3323     0.7251      1.038         19        640: 100%|██████████| 221/221 [01:01<00:00,  3.61it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
all        801        944      0.945      0.855      0.933      0.791
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
55/100      2.31G     0.3277     0.7204      1.031         32        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.39it/s]
all        801        944      0.945      0.854      0.931      0.791
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
56/100      2.31G      0.312     0.6976      1.026         28        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
all        801        944      0.942      0.854      0.929      0.787

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     57/100      2.34G     0.3258     0.7126      1.031         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.59it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
                   all        801        944      0.946      0.863      0.936      0.796

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     58/100      2.32G     0.3188     0.6987      1.027         25        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.44it/s]
                   all        801        944      0.929      0.884      0.936      0.792

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     59/100      2.34G     0.3213     0.7049      1.029         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
                   all        801        944      0.961      0.848      0.936      0.798
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
60/100      2.32G     0.3218     0.6902      1.025         17        640: 100%|██████████| 221/221 [01:00<00:00,  3.66it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.26it/s]
all        801        944      0.954      0.856      0.938      0.793
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
61/100      2.33G     0.3145     0.6979      1.023         23        640: 100%|██████████| 221/221 [01:00<00:00,  3.66it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.40it/s]
all        801        944       0.96      0.849      0.939      0.795

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     62/100      2.33G     0.3158     0.6972      1.025         21        640: 100%|██████████| 221/221 [00:59<00:00,  3.70it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
                   all        801        944      0.944      0.871      0.941      0.799
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
63/100      2.31G     0.3184     0.6921      1.023         21        640: 100%|██████████| 221/221 [00:59<00:00,  3.70it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
all        801        944      0.929      0.892      0.944      0.801

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     64/100      2.33G     0.3043     0.6813      1.019         19        640: 100%|██████████| 221/221 [01:00<00:00,  3.64it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.942      0.885      0.944      0.801

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     65/100      2.34G     0.3033     0.6662      1.015         24        640: 100%|██████████| 221/221 [00:59<00:00,  3.69it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.45it/s]
                   all        801        944      0.941      0.882      0.945      0.798

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     66/100      2.34G     0.2936     0.6544      1.011         19        640: 100%|██████████| 221/221 [00:59<00:00,  3.70it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.944      0.883      0.941      0.804
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
67/100      2.32G     0.3121     0.6659      1.019         14        640: 100%|██████████| 221/221 [01:00<00:00,  3.66it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.32it/s]
all        801        944      0.944      0.876      0.943        0.8
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
68/100      2.31G     0.3024     0.6615      1.017         21        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
all        801        944      0.961      0.872      0.943      0.798

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     69/100      2.34G     0.2972     0.6424      1.009         29        640: 100%|██████████| 221/221 [00:59<00:00,  3.70it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.39it/s]
                   all        801        944      0.934      0.884      0.944      0.803

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     70/100      2.34G      0.304     0.6561      1.011         23        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.31it/s]
                   all        801        944      0.957      0.869      0.941      0.799
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
71/100      2.32G     0.2957     0.6398       1.01         28        640: 100%|██████████| 221/221 [01:00<00:00,  3.64it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.45it/s]
all        801        944      0.956      0.877      0.945      0.798

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     72/100      2.33G       0.29     0.6376      1.013         16        640: 100%|██████████| 221/221 [00:59<00:00,  3.70it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
                   all        801        944      0.959       0.87      0.944      0.795

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     73/100      2.34G     0.2937     0.6395      1.012         22        640: 100%|██████████| 221/221 [00:56<00:00,  3.89it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.22it/s]
                   all        801        944      0.942        0.9      0.952      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
74/100      2.32G     0.2934     0.6327      1.009         20        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.953      0.894       0.95      0.805

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     75/100      2.33G     0.2877     0.6344      1.005         20        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.31it/s]
                   all        801        944      0.942      0.882      0.944        0.8
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
76/100      2.31G     0.2932     0.6258       1.01         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.959      0.881      0.947      0.802

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     77/100      2.34G     0.2893     0.6262      1.001         29        640: 100%|██████████| 221/221 [01:00<00:00,  3.65it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.958      0.883      0.948      0.802

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     78/100      2.32G     0.2845     0.6213      1.005         23        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.957      0.888      0.949      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
79/100      2.36G     0.2964     0.6227      1.011         27        640: 100%|██████████| 221/221 [01:01<00:00,  3.59it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944       0.96      0.893      0.952      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
80/100      2.34G     0.2834     0.6178      1.003         22        640: 100%|██████████| 221/221 [01:03<00:00,  3.49it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.15it/s]
all        801        944      0.953      0.885      0.949      0.808

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     81/100      2.33G     0.2814     0.6094      1.001         21        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.30it/s]
                   all        801        944      0.976      0.874      0.948       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     82/100      2.33G     0.2851     0.6114      1.002         19        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.31it/s]
                   all        801        944      0.944      0.891      0.951      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
83/100      2.25G     0.2873     0.6165      1.005         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.59it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.25it/s]
all        801        944      0.946      0.898      0.953       0.81
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
84/100      2.29G     0.2738     0.5892     0.9976         24        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.30it/s]
all        801        944      0.961      0.894      0.953      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
85/100      2.33G     0.2806     0.6047     0.9989         24        640: 100%|██████████| 221/221 [01:01<00:00,  3.57it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.959        0.9      0.953      0.814
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
86/100      2.31G     0.2663     0.5876     0.9973         13        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.26it/s]
all        801        944      0.962      0.897      0.954      0.812
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
87/100      2.23G     0.2789     0.5952      1.002         27        640: 100%|██████████| 221/221 [01:02<00:00,  3.56it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.22it/s]
all        801        944      0.963      0.889      0.953       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     88/100      2.31G     0.2743     0.6011     0.9957         17        640: 100%|██████████| 221/221 [01:02<00:00,  3.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.29it/s]
                   all        801        944      0.963       0.89      0.954      0.812
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
89/100      2.32G     0.2682     0.5757     0.9901         18        640: 100%|██████████| 221/221 [01:05<00:00,  3.38it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.952      0.896      0.953      0.813
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
90/100      2.32G     0.2677     0.5886     0.9923         23        640: 100%|██████████| 221/221 [01:02<00:00,  3.56it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944      0.962      0.902      0.956      0.815
Closing dataloader mosaic

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     91/100      2.24G     0.2371     0.3708     0.9426         12        640: 100%|██████████| 221/221 [00:58<00:00,  3.77it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.44it/s]
                   all        801        944       0.96      0.895      0.954      0.813

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     92/100      2.31G     0.2269     0.3671     0.9415         12        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
                   all        801        944      0.943      0.912      0.954      0.811

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     93/100      2.32G     0.2265     0.3608     0.9334         12        640: 100%|██████████| 221/221 [01:02<00:00,  3.56it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
                   all        801        944      0.959      0.896      0.955      0.816
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
94/100      2.32G      0.226     0.3587     0.9379         12        640: 100%|██████████| 221/221 [00:59<00:00,  3.72it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
all        801        944      0.954      0.896      0.954       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     95/100      2.24G     0.2196     0.3552     0.9352         10        640: 100%|██████████| 221/221 [01:02<00:00,  3.52it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
                   all        801        944      0.951        0.9      0.956      0.817
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
96/100      2.31G     0.2198     0.3491     0.9328         15        640: 100%|██████████| 221/221 [01:02<00:00,  3.54it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.25it/s]
all        801        944      0.951      0.902      0.955      0.813
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
97/100      2.32G     0.2149      0.349     0.9303         12        640: 100%|██████████| 221/221 [00:59<00:00,  3.72it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.31it/s]
all        801        944      0.951      0.905      0.956      0.817

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     98/100      2.32G     0.2123     0.3434     0.9247         10        640: 100%|██████████| 221/221 [00:59<00:00,  3.69it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.29it/s]
                   all        801        944      0.961      0.901      0.958      0.819
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
99/100      2.25G     0.2123     0.3463     0.9232         12        640: 100%|██████████| 221/221 [01:00<00:00,  3.66it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.42it/s]
all        801        944      0.961      0.907      0.958       0.82

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    100/100      2.31G     0.2125     0.3399     0.9252         10        640: 100%|██████████| 221/221 [01:00<00:00,  3.68it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.42it/s]
                   all        801        944      0.957      0.902      0.958      0.817

100 epochs completed in 2.089 hours.
Optimizer stripped from runs\ablation\0309cbamv5\cbam\weights\last.pt, 6.4MB
Optimizer stripped from runs\ablation\0309cbamv5\cbam\weights\best.pt, 6.4MB

Validating runs\ablation\0309cbamv5\cbam\weights\best.pt...
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
YOLOv8n-cbam summary (fused): 176 layers, 3074463 parameters, 0 gradients, 8.2 GFLOPs
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.56it/s]
all        801        944      0.961      0.907      0.958       0.82
Green Light        801        122      0.877      0.705      0.831      0.476
Red Light        801        108      0.828      0.731      0.813      0.487
Speed Limit 100        801         52       0.96      0.962       0.99      0.885
Speed Limit 110        801         17       0.94       0.93      0.982      0.894
Speed Limit 120        801         60      0.995      0.983      0.987      0.905
Speed Limit 20        801         56      0.976      0.982      0.992      0.871
Speed Limit 30        801         74      0.987      0.959      0.981      0.917
Speed Limit 40        801         55      0.949      0.982      0.985       0.87
Speed Limit 50        801         71          1      0.855      0.963      0.858
Speed Limit 60        801         76      0.954      0.908      0.967      0.869
Speed Limit 70        801         78          1      0.974      0.992        0.9
Speed Limit 80        801         56          1      0.928      0.994       0.86
Speed Limit 90        801         38      0.992      0.816      0.942      0.762
Stop        801         81      0.993      0.988      0.994      0.927
Speed: 0.5ms preprocess, 3.5ms inference, 0.0ms loss, 2.0ms postprocess per image
Results saved to runs\ablation\0309finalv5/final

======================================================================
✅ 实验 [fianl] 训练完成!
======================================================================
📁 结果保存: runs/ablation/0309finalv5/final/
📊 训练曲线: runs/ablation/0309finalv5/final/results.png
🏆 最佳模型: runs/ablation/0309finalv5/final/weights/best.pt

📈 训练结果摘要:
mAP@0.5      : 0.9580
mAP@0.5:0.95 : 0.8201
Precision    : 0.9608
Recall       : 0.9073
======================================================================

进程已结束，退出代码为 0
