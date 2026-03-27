D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\.venv\Scripts\python.exe D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\trainfinal.py
======================================================================
🚀 开始消融实验: CBAM
======================================================================

⚠️  当前实验需要使用 CIoU 损失!
请确保 loss.py 中的修改如下:
   ----------------------------------------
在 BboxLoss.forward() 中:
✅ 使用: iou = bbox_iou(..., CIoU=True)
✅ 使用: loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
❌ 注释: # loss_wiou = bbox_wiou(...)
   ----------------------------------------
按回车键确认已修改loss.py...

📦 加载模型: YOLOv8n-CBAM (改进版)

======================================================================
⏰ 开始训练...
======================================================================

New https://pypi.org/project/ultralytics/8.4.21 available 😃 Update with 'pip install -U ultralytics'
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
engine\trainer: task=detect, mode=train, model=yolov8n-cbam.yaml, data=traffic_sign.yaml, epochs=100, time=None, patience=50, batch=16, imgsz=640, save=True, save_period=-1, cache=False, device=0, workers=4, project=runs/ablation/030602cbamv2, name=cbam, exist_ok=False, pretrained=False, optimizer=auto, verbose=True, seed=0, deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=10, resume=False, amp=True, fraction=1.0, profile=False, freeze=None, multi_scale=False, overlap_mask=True, mask_ratio=4, dropout=0.0, val=True, split=val, save_json=False, save_hybrid=False, conf=None, iou=0.7, max_det=300, half=False, dnn=False, plots=True, source=None, vid_stride=1, stream_buffer=False, visualize=False, augment=False, agnostic_nms=False, classes=None, retina_masks=False, embed=None, show=False, save_frames=False, save_txt=False, save_conf=False, save_crop=False, show_labels=True, show_conf=True, show_boxes=True, line_width=None, format=torchscript, keras=False, optimize=False, int8=False, dynamic=False, simplify=False, opset=None, workspace=4, nms=False, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, box=7.5, cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, label_smoothing=0.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0, auto_augment=randaugment, erasing=0.4, crop_fraction=1.0, cfg=None, tracker=botsort.yaml, save_dir=runs\ablation\030602cbamv2\cbam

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
10                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
11             [-1, 6]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
12                  -1  1    148224  ultralytics.nn.modules.block.C2f             [384, 128, 1]                 
13                  -1  1     16610  ultralytics.nn.modules.conv.CBAM             [128]                         
14                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
15             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
16                  -1  1     37248  ultralytics.nn.modules.block.C2f             [192, 64, 1]                  
17                  -1  1      4258  ultralytics.nn.modules.conv.CBAM             [64]                          
18                  -1  1     36992  ultralytics.nn.modules.conv.Conv             [64, 64, 3, 2]                
19            [-1, 13]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
20                  -1  1    123648  ultralytics.nn.modules.block.C2f             [192, 128, 1]                 
21                  -1  1     16610  ultralytics.nn.modules.conv.CBAM             [128]                         
22                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
23             [-1, 9]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
24                  -1  1    493056  ultralytics.nn.modules.block.C2f             [384, 256, 1]                 
25                  -1  1     65890  ultralytics.nn.modules.conv.CBAM             [256]                         
26        [17, 21, 25]  1    754237  ultralytics.nn.modules.head.Detect           [15, [64, 128, 256]]          
YOLOv8n-cbam summary: 257 layers, 3117141 parameters, 3117125 gradients, 8.3 GFLOPs

Freezing layer 'model.26.dfl.conv.weight'
AMP: running Automatic Mixed Precision (AMP) checks with YOLOv8n...
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\yolo19resource\ultralytics\utils\checks.py:639: FutureWarning: `torch.cuda.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('cuda', args...)` instead.
with torch.cuda.amp.autocast(True):
AMP: checks passed ✅
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\yolo19resource\ultralytics\engine\trainer.py:271: FutureWarning: `torch.cuda.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('cuda', args...)` instead.
self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
train: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\datasets\mineset\train\labels... 3530 images, 3 backgrounds, 0 corrupt: 100%|██████████| 3530/3530 [00:01<00:00, 2420.81it/s]
train: New cache created: D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\datasets\mineset\train\labels.cache
val: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\datasets\mineset\valid\labels... 801 images, 0 backgrounds, 0 corrupt: 100%|██████████| 801/801 [00:00<00:00, 1335.10it/s]
val: New cache created: D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_cbam\datasets\mineset\valid\labels.cache
Plotting labels to runs\ablation\030602cbamv2\cbam\labels.jpg...
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically...
optimizer: AdamW(lr=0.000526, momentum=0.9) with parameter groups 57 weight(decay=0.0), 72 weight(decay=0.0005), 67 bias(decay=0.0)
Image sizes 640 train, 640 val
Using 4 dataloader workers
Logging results to runs\ablation\030602cbamv2\cbam
Starting training for 100 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/100      2.28G      3.058      5.324      4.105         31        640: 100%|██████████| 221/221 [01:01<00:00,  3.60it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.38it/s]
                   all        801        944      0.761     0.0913     0.0488     0.0161
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
2/100      2.38G      2.436      4.415      3.087         18        640: 100%|██████████| 221/221 [01:02<00:00,  3.51it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.89it/s]
all        801        944      0.254      0.216     0.0977      0.055
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
3/100      2.39G      1.764      3.398       2.21         21        640: 100%|██████████| 221/221 [01:11<00:00,  3.08it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944      0.103      0.308      0.153      0.106

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      4/100      2.41G      1.393      2.803      1.773         18        640: 100%|██████████| 221/221 [01:09<00:00,  3.20it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.16it/s]
                   all        801        944      0.192      0.369      0.216      0.161
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
5/100      2.42G      1.217      2.448      1.572         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.16it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
all        801        944      0.227      0.403      0.223      0.169

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      6/100      2.42G      1.121      2.215      1.458         20        640: 100%|██████████| 221/221 [01:09<00:00,  3.19it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
                   all        801        944      0.232        0.4      0.247      0.175
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
7/100      2.44G      1.048      2.073      1.394         24        640: 100%|██████████| 221/221 [01:07<00:00,  3.26it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
all        801        944      0.219      0.556      0.284      0.228
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
8/100      2.46G     0.9779      1.944      1.333         16        640: 100%|██████████| 221/221 [00:59<00:00,  3.74it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.68it/s]
all        801        944      0.242      0.456      0.298      0.229
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
9/100      2.47G     0.9527      1.899      1.303         22        640: 100%|██████████| 221/221 [01:07<00:00,  3.26it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944       0.29      0.542      0.322      0.244
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
10/100      2.47G     0.9102      1.809      1.267         21        640: 100%|██████████| 221/221 [01:01<00:00,  3.58it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.35it/s]
all        801        944      0.277      0.461      0.349      0.273
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
11/100      2.49G     0.8983      1.743      1.255         23        640: 100%|██████████| 221/221 [01:03<00:00,  3.45it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
all        801        944      0.436      0.446      0.369      0.294

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     12/100      2.51G     0.8563      1.692      1.225         26        640: 100%|██████████| 221/221 [01:08<00:00,  3.24it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
                   all        801        944      0.609      0.427      0.444      0.359

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     13/100      2.52G     0.8536      1.631      1.216         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
                   all        801        944      0.376      0.542      0.458      0.372

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     14/100      2.52G     0.8362      1.578      1.197         18        640: 100%|██████████| 221/221 [01:10<00:00,  3.15it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.22it/s]
                   all        801        944      0.501      0.569      0.495      0.402
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
15/100      2.55G     0.8218      1.518      1.189         18        640: 100%|██████████| 221/221 [01:10<00:00,  3.14it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944       0.54      0.599      0.606      0.494

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     16/100      2.56G     0.8038      1.458       1.17         22        640: 100%|██████████| 221/221 [00:57<00:00,  3.85it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.49it/s]
                   all        801        944      0.615      0.619      0.643      0.536
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
17/100      2.57G     0.8003      1.385      1.162         20        640: 100%|██████████| 221/221 [00:52<00:00,  4.17it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.22it/s]
all        801        944      0.775      0.534       0.64      0.535
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
18/100      2.59G      0.786      1.343      1.161         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944      0.716      0.596      0.693       0.58
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
19/100      2.59G     0.7742      1.285      1.149         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.25it/s]
all        801        944      0.682      0.663      0.721      0.603
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
20/100      2.61G     0.7746      1.229      1.142         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.18it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
all        801        944      0.718      0.672      0.747      0.621
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
21/100      2.62G     0.7681      1.185       1.13         22        640: 100%|██████████| 221/221 [01:10<00:00,  3.16it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
all        801        944      0.784      0.682      0.756      0.634
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
22/100      2.64G     0.7452      1.159      1.125         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.88it/s]
all        801        944      0.748      0.696      0.759      0.638
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
23/100      2.65G     0.7385      1.128      1.118         19        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.85it/s]
all        801        944      0.777        0.7      0.775       0.65
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
24/100      2.68G     0.7367      1.104      1.112         27        640: 100%|██████████| 221/221 [01:09<00:00,  3.18it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.29it/s]
all        801        944      0.757      0.725      0.797      0.672
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
25/100      2.67G     0.7247      1.083      1.103         19        640: 100%|██████████| 221/221 [01:01<00:00,  3.61it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
all        801        944      0.873      0.712      0.816      0.688
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
26/100      2.67G     0.7178      1.055      1.101         25        640: 100%|██████████| 221/221 [01:10<00:00,  3.16it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.76it/s]
all        801        944      0.865      0.725      0.827      0.699
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
27/100       2.7G     0.7101      1.037      1.089         23        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:22<00:00,  1.16it/s]
all        801        944      0.831      0.732      0.821      0.688
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
28/100      2.71G     0.7177      1.036      1.092         28        640: 100%|██████████| 221/221 [01:09<00:00,  3.18it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.36it/s]
all        801        944      0.811      0.769      0.827      0.703

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     29/100      2.72G     0.7109      1.004      1.086         30        640: 100%|██████████| 221/221 [01:13<00:00,  2.99it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.91it/s]
                   all        801        944      0.859      0.758      0.842      0.713

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     30/100      2.72G      0.704      0.978       1.09         20        640: 100%|██████████| 221/221 [01:09<00:00,  3.20it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:07<00:00,  3.70it/s]
                   all        801        944      0.846      0.762      0.838      0.705

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     31/100      2.75G     0.7056     0.9803      1.089         21        640: 100%|██████████| 221/221 [00:58<00:00,  3.77it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.33it/s]
                   all        801        944      0.891      0.774      0.864      0.732

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     32/100      2.76G     0.6777     0.9398      1.075         25        640: 100%|██████████| 221/221 [01:04<00:00,  3.41it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.28it/s]
                   all        801        944      0.897       0.79      0.879      0.746
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
33/100      2.77G     0.6838     0.9304      1.076         30        640: 100%|██████████| 221/221 [01:03<00:00,  3.47it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.39it/s]
all        801        944      0.901      0.778      0.874      0.743
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
34/100      2.77G     0.6763     0.9157       1.07         18        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.54it/s]
all        801        944      0.917      0.796       0.89      0.752

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     35/100       2.8G     0.6701     0.9014      1.065         22        640: 100%|██████████| 221/221 [00:58<00:00,  3.77it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.63it/s]
                   all        801        944       0.91      0.794      0.881      0.745
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
36/100      2.81G     0.6724      0.899      1.062         13        640: 100%|██████████| 221/221 [01:09<00:00,  3.18it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:29<00:00,  1.15s/it]
all        801        944      0.908      0.803      0.884      0.753
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
37/100      2.82G     0.6662     0.8732       1.06         25        640: 100%|██████████| 221/221 [01:09<00:00,  3.20it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.49it/s]
all        801        944      0.889      0.822      0.886      0.753

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     38/100      2.83G     0.6598     0.8533      1.054         20        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.64it/s]
                   all        801        944      0.907      0.805      0.894      0.767
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
39/100      2.85G     0.6645     0.8626       1.06         25        640: 100%|██████████| 221/221 [01:10<00:00,  3.12it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.98it/s]
all        801        944      0.901      0.811      0.892      0.759
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
40/100      2.86G      0.657     0.8471      1.053         26        640: 100%|██████████| 221/221 [01:08<00:00,  3.22it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.24it/s]
all        801        944      0.887      0.829      0.899      0.762
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
41/100      2.88G     0.6406     0.8214      1.044         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.16it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.05it/s]
all        801        944      0.919      0.827      0.904       0.77
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
42/100      2.88G      0.641     0.8293      1.046         26        640: 100%|██████████| 221/221 [01:08<00:00,  3.21it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.83it/s]
all        801        944       0.91       0.83      0.902      0.766
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
43/100       2.9G     0.6436     0.8185       1.05         25        640: 100%|██████████| 221/221 [01:01<00:00,  3.61it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.62it/s]
all        801        944      0.917      0.807      0.896      0.761

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     44/100      2.91G     0.6346     0.8021      1.046         24        640: 100%|██████████| 221/221 [00:47<00:00,  4.70it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.90it/s]
                   all        801        944      0.937      0.831      0.912      0.777
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
45/100      2.93G      0.638     0.8102      1.045         21        640: 100%|██████████| 221/221 [00:46<00:00,  4.79it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.89it/s]
all        801        944      0.933      0.829       0.91       0.78

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     46/100      2.93G     0.6347     0.7903      1.041         27        640: 100%|██████████| 221/221 [00:46<00:00,  4.80it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.90it/s]
                   all        801        944      0.923      0.848      0.911      0.779
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
47/100      2.95G     0.6363     0.7777      1.035         24        640: 100%|██████████| 221/221 [00:46<00:00,  4.78it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.94it/s]
all        801        944      0.937      0.829      0.915      0.778

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     48/100      2.97G     0.6321     0.7755       1.04         21        640: 100%|██████████| 221/221 [00:46<00:00,  4.77it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.94it/s]
                   all        801        944      0.911       0.84      0.906      0.774

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     49/100      2.98G     0.6293     0.7634      1.038         25        640: 100%|██████████| 221/221 [00:46<00:00,  4.78it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.89it/s]
                   all        801        944      0.941      0.846      0.914      0.779

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     50/100         3G     0.6279     0.7658      1.038         19        640: 100%|██████████| 221/221 [00:46<00:00,  4.78it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.98it/s]
                   all        801        944      0.922      0.852      0.918      0.783

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     51/100         3G     0.6282     0.7573      1.031         22        640: 100%|██████████| 221/221 [00:46<00:00,  4.79it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.91it/s]
                   all        801        944      0.946      0.857      0.924       0.79
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
52/100      3.02G     0.6117     0.7366      1.026         23        640: 100%|██████████| 221/221 [00:46<00:00,  4.78it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:06<00:00,  4.27it/s]
all        801        944      0.921      0.849      0.916      0.782

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     53/100      3.03G     0.6117     0.7417      1.027         18        640: 100%|██████████| 221/221 [00:46<00:00,  4.79it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.80it/s]
                   all        801        944      0.942      0.851      0.921       0.79
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
54/100      3.05G     0.6169     0.7271      1.029         19        640: 100%|██████████| 221/221 [00:47<00:00,  4.69it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.70it/s]
all        801        944      0.931      0.862      0.925       0.79

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     55/100      3.06G     0.6045     0.7197      1.023         32        640: 100%|██████████| 221/221 [01:10<00:00,  3.12it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.43it/s]
                   all        801        944      0.932      0.862      0.925      0.784

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     56/100      3.07G     0.5952     0.7034       1.02         28        640: 100%|██████████| 221/221 [01:07<00:00,  3.26it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.41it/s]
                   all        801        944      0.948      0.864      0.929      0.793
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
57/100      3.08G     0.6111     0.7162      1.021         20        640: 100%|██████████| 221/221 [01:10<00:00,  3.13it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.39it/s]
all        801        944      0.953      0.843      0.921      0.788

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     58/100      3.08G     0.5981     0.6981      1.018         25        640: 100%|██████████| 221/221 [01:08<00:00,  3.20it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.26it/s]
                   all        801        944      0.944      0.858      0.928      0.793

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     59/100      3.11G     0.6024     0.7023      1.021         20        640: 100%|██████████| 221/221 [01:10<00:00,  3.14it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.28it/s]
                   all        801        944      0.957      0.852      0.928      0.792
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
60/100      3.12G     0.6033      0.696      1.015         17        640: 100%|██████████| 221/221 [01:48<00:00,  2.04it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:22<00:00,  1.15it/s]
all        801        944      0.944       0.86      0.929      0.794

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     61/100      3.13G     0.5946     0.7042      1.016         23        640: 100%|██████████| 221/221 [01:11<00:00,  3.09it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.76it/s]
                   all        801        944      0.917      0.851      0.921      0.783
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
62/100      3.13G     0.5945     0.6972      1.015         21        640: 100%|██████████| 221/221 [02:11<00:00,  1.68it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:22<00:00,  1.14it/s]
all        801        944      0.937       0.84      0.924      0.785
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
63/100      3.16G     0.5993     0.6961      1.015         21        640: 100%|██████████| 221/221 [01:10<00:00,  3.12it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.37it/s]
all        801        944      0.947      0.869      0.931      0.796

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     64/100      3.18G     0.5863      0.681      1.011         19        640: 100%|██████████| 221/221 [01:09<00:00,  3.18it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.31it/s]
                   all        801        944      0.939      0.863      0.929      0.794

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     65/100       3.2G     0.5814     0.6636      1.007         24        640: 100%|██████████| 221/221 [01:12<00:00,  3.07it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:28<00:00,  1.09s/it]
                   all        801        944      0.956      0.871      0.936      0.796

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     66/100      3.18G     0.5697     0.6604      1.002         19        640: 100%|██████████| 221/221 [01:09<00:00,  3.20it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.36it/s]
                   all        801        944      0.953      0.863      0.935      0.801

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     67/100      3.21G     0.5886     0.6715      1.012         14        640: 100%|██████████| 221/221 [01:17<00:00,  2.86it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:28<00:00,  1.09s/it]
                   all        801        944      0.961      0.842      0.933      0.798

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     68/100      3.22G      0.575     0.6715      1.008         21        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.31it/s]
                   all        801        944      0.949      0.879      0.938      0.803
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
69/100      3.23G     0.5705     0.6494      1.001         29        640: 100%|██████████| 221/221 [01:17<00:00,  2.86it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.29it/s]
all        801        944      0.966      0.861      0.935      0.801
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
70/100      3.24G     0.5745     0.6635      1.003         23        640: 100%|██████████| 221/221 [01:15<00:00,  2.92it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:21<00:00,  1.19it/s]
all        801        944      0.951      0.851       0.93      0.793
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
71/100      3.26G     0.5688      0.651      1.002         28        640: 100%|██████████| 221/221 [01:16<00:00,  2.88it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:25<00:00,  1.03it/s]
all        801        944      0.953      0.855      0.932      0.799
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
72/100      3.27G     0.5654     0.6377      1.007         16        640: 100%|██████████| 221/221 [01:16<00:00,  2.89it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.32it/s]
all        801        944      0.957      0.861      0.931      0.794
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
73/100       3.3G     0.5712     0.6498      1.003         22        640: 100%|██████████| 221/221 [01:20<00:00,  2.76it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:30<00:00,  1.16s/it]
all        801        944      0.958      0.858      0.935      0.805

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     74/100      3.29G     0.5686     0.6379      1.002         20        640: 100%|██████████| 221/221 [01:33<00:00,  2.37it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:41<00:00,  1.59s/it]
                   all        801        944      0.942      0.858      0.935      0.797
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
75/100      3.31G     0.5674     0.6401     0.9978         20        640: 100%|██████████| 221/221 [01:32<00:00,  2.40it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.26it/s]
all        801        944      0.947      0.883      0.943      0.805
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
76/100      3.32G     0.5656     0.6256     0.9998         22        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.70it/s]
all        801        944      0.941      0.883      0.942      0.805

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     77/100      3.34G     0.5591     0.6256     0.9916         29        640: 100%|██████████| 221/221 [00:57<00:00,  3.86it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:26<00:00,  1.01s/it]
                   all        801        944      0.963      0.865      0.932      0.796

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     78/100      3.34G     0.5495     0.6209     0.9973         23        640: 100%|██████████| 221/221 [01:27<00:00,  2.53it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:23<00:00,  1.12it/s]
                   all        801        944      0.949      0.881      0.945      0.805

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     79/100      3.36G     0.5651     0.6229      1.001         27        640: 100%|██████████| 221/221 [01:39<00:00,  2.22it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:34<00:00,  1.34s/it]
                   all        801        944      0.967      0.859      0.943      0.807

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     80/100      3.37G     0.5543     0.6234     0.9979         22        640: 100%|██████████| 221/221 [01:25<00:00,  2.59it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:23<00:00,  1.12it/s]
                   all        801        944      0.934      0.878       0.94      0.805
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
81/100      3.39G     0.5505     0.6199      0.993         21        640: 100%|██████████| 221/221 [01:14<00:00,  2.96it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.34it/s]
all        801        944      0.969      0.863       0.94      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
82/100      3.39G     0.5564     0.6177      0.996         19        640: 100%|██████████| 221/221 [01:08<00:00,  3.22it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.37it/s]
all        801        944      0.935      0.882      0.944      0.806

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     83/100      3.42G     0.5599     0.6193     0.9971         20        640: 100%|██████████| 221/221 [01:08<00:00,  3.21it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.38it/s]
                   all        801        944       0.93      0.884      0.945       0.81
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
84/100      3.43G     0.5408     0.5928     0.9922         24        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:36<00:00,  1.42s/it]
all        801        944      0.949      0.869      0.942      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
85/100      3.44G      0.546     0.6055      0.993         24        640: 100%|██████████| 221/221 [01:08<00:00,  3.22it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.38it/s]
all        801        944       0.96      0.881      0.949      0.813
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
86/100      3.44G      0.533     0.5887     0.9915         13        640: 100%|██████████| 221/221 [01:15<00:00,  2.93it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.30it/s]
all        801        944      0.953      0.876      0.947      0.811

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     87/100      3.46G     0.5447     0.5979     0.9951         27        640: 100%|██████████| 221/221 [01:15<00:00,  2.94it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:22<00:00,  1.17it/s]
                   all        801        944      0.949      0.868      0.944      0.807

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     88/100      3.48G     0.5434     0.6012     0.9893         17        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.01it/s]
                   all        801        944      0.935      0.876      0.941       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     89/100      3.49G      0.534      0.576     0.9836         18        640: 100%|██████████| 221/221 [00:53<00:00,  4.16it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.31it/s]
                   all        801        944      0.961      0.866      0.946      0.808

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     90/100      3.49G     0.5332     0.5884     0.9861         23        640: 100%|██████████| 221/221 [00:47<00:00,  4.62it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.74it/s]
                   all        801        944      0.938      0.878      0.946      0.809
Closing dataloader mosaic

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     91/100      3.52G     0.5064     0.3811     0.9321         12        640: 100%|██████████| 221/221 [02:38<00:00,  1.40it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.62it/s]
                   all        801        944      0.957      0.879      0.942      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
92/100      3.51G     0.5015      0.372     0.9327         12        640: 100%|██████████| 221/221 [01:28<00:00,  2.50it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:25<00:00,  1.03it/s]
all        801        944      0.953       0.88      0.945      0.809
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
93/100      3.55G     0.4989     0.3626     0.9245         12        640: 100%|██████████| 221/221 [01:29<00:00,  2.47it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.32it/s]
all        801        944      0.949      0.881      0.945       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     94/100      3.54G     0.4955     0.3668     0.9269         12        640: 100%|██████████| 221/221 [01:30<00:00,  2.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:30<00:00,  1.18s/it]
                   all        801        944       0.97      0.868      0.945       0.81
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
95/100      3.55G     0.4855     0.3602     0.9219         10        640: 100%|██████████| 221/221 [02:03<00:00,  1.80it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:37<00:00,  1.46s/it]
all        801        944      0.951      0.873      0.942       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     96/100      3.58G      0.491     0.3532     0.9255         15        640: 100%|██████████| 221/221 [03:12<00:00,  1.15it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [01:16<00:00,  2.96s/it]
                   all        801        944      0.961      0.869      0.944       0.81
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
97/100      3.57G     0.4891     0.3555     0.9223         12        640: 100%|██████████| 221/221 [01:51<00:00,  1.99it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:29<00:00,  1.14s/it]
all        801        944      0.964      0.868      0.943      0.811
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
98/100      3.57G     0.4801     0.3513     0.9189         10        640: 100%|██████████| 221/221 [00:59<00:00,  3.71it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.13it/s]
all        801        944      0.958      0.875      0.945      0.811

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     99/100      3.62G     0.4808     0.3565     0.9145         12        640: 100%|██████████| 221/221 [01:56<00:00,  1.90it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.28it/s]
                   all        801        944      0.966      0.878      0.945      0.809
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
100/100      3.61G     0.4783     0.3472      0.917         10        640: 100%|██████████| 221/221 [00:47<00:00,  4.65it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.46it/s]
all        801        944      0.963      0.876      0.946      0.813

100 epochs completed in 2.492 hours.
Optimizer stripped from runs\ablation\030602cbamv2\cbam\weights\last.pt, 6.5MB
Optimizer stripped from runs\ablation\030602cbamv2\cbam\weights\best.pt, 6.5MB

Validating runs\ablation\030602cbamv2\cbam\weights\best.pt...
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
YOLOv8n-cbam summary (fused): 200 layers, 3111941 parameters, 0 gradients, 8.2 GFLOPs
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
all        801        944       0.96      0.881      0.949      0.814
Green Light        801        122      0.868      0.689       0.81      0.476
Red Light        801        108       0.89      0.675      0.811      0.468
Speed Limit 100        801         52      0.924      0.923      0.982      0.883
Speed Limit 110        801         17      0.892      0.974       0.99      0.897
Speed Limit 120        801         60          1      0.945      0.992      0.911
Speed Limit 20        801         56          1       0.98      0.986      0.874
Speed Limit 30        801         74      0.952      0.959      0.979      0.909
Speed Limit 40        801         55          1      0.908      0.979      0.856
Speed Limit 50        801         71      0.991      0.817      0.953      0.859
Speed Limit 60        801         76       0.97      0.908      0.959      0.858
Speed Limit 70        801         78      0.986      0.962      0.985      0.901
Speed Limit 80        801         56       0.98      0.884      0.976      0.857
Speed Limit 90        801         38          1      0.705      0.888      0.727
Stop        801         81      0.982          1      0.995      0.914
Speed: 0.4ms preprocess, 4.0ms inference, 0.0ms loss, 2.5ms postprocess per image
Results saved to runs\ablation\030602cbamv2\cbam

======================================================================
✅ 实验 [CBAM] 训练完成!
======================================================================
📁 结果保存: runs/ablation/030602cbamv2/cbam/
📊 训练曲线: runs/ablation/030602cbamv2/cbam/results.png
🏆 最佳模型: runs/ablation/030602cbamv2/cbam/weights/best.pt

📈 训练结果摘要:
mAP@0.5      : 0.9489
mAP@0.5:0.95 : 0.8136
Precision    : 0.9596
Recall       : 0.8805
======================================================================

进程已结束，退出代码为 0
