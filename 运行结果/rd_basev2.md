D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\.venv\Scripts\python.exe D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\trainfinal.py
======================================================================
🚀 开始消融实验: BASELINE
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

📦 加载模型: YOLOv8n (标准版)

======================================================================
⏰ 开始训练...
======================================================================

New https://pypi.org/project/ultralytics/8.4.21 available 😃 Update with 'pip install -U ultralytics'
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
engine\trainer: task=detect, mode=train, model=yolov8n.yaml, data=traffic_sign.yaml, epochs=100, time=None, patience=50, batch=16, imgsz=640, save=True, save_period=-1, cache=False, device=0, workers=4, project=runs/ablation/030602basev2, name=baseline, exist_ok=False, pretrained=True, optimizer=auto, verbose=True, seed=0, deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=10, resume=False, amp=True, fraction=1.0, profile=False, freeze=None, multi_scale=False, overlap_mask=True, mask_ratio=4, dropout=0.0, val=True, split=val, save_json=False, save_hybrid=False, conf=None, iou=0.7, max_det=300, half=False, dnn=False, plots=True, source=None, vid_stride=1, stream_buffer=False, visualize=False, augment=False, agnostic_nms=False, classes=None, retina_masks=False, embed=None, show=False, save_frames=False, save_txt=False, save_conf=False, save_crop=False, show_labels=True, show_conf=True, show_boxes=True, line_width=None, format=torchscript, keras=False, optimize=False, int8=False, dynamic=False, simplify=False, opset=None, workspace=4, nms=False, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, box=7.5, cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, label_smoothing=0.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0, auto_augment=randaugment, erasing=0.4, crop_fraction=1.0, cfg=None, tracker=botsort.yaml, save_dir=runs\ablation\030602basev2\baseline
Overriding model.yaml nc=80 with nc=15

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
13                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
14             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
15                  -1  1     37248  ultralytics.nn.modules.block.C2f             [192, 64, 1]                  
16                  -1  1     36992  ultralytics.nn.modules.conv.Conv             [64, 64, 3, 2]                
17            [-1, 12]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
18                  -1  1    123648  ultralytics.nn.modules.block.C2f             [192, 128, 1]                 
19                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
20             [-1, 9]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
21                  -1  1    493056  ultralytics.nn.modules.block.C2f             [384, 256, 1]                 
22        [15, 18, 21]  1    754237  ultralytics.nn.modules.head.Detect           [15, [64, 128, 256]]          
YOLOv8n summary: 225 layers, 3013773 parameters, 3013757 gradients, 8.2 GFLOPs

Freezing layer 'model.22.dfl.conv.weight'
AMP: running Automatic Mixed Precision (AMP) checks with YOLOv8n...
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\yolo19resource\ultralytics\utils\checks.py:639: FutureWarning: `torch.cuda.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('cuda', args...)` instead.
with torch.cuda.amp.autocast(True):
AMP: checks passed ✅
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\yolo19resource\ultralytics\engine\trainer.py:271: FutureWarning: `torch.cuda.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('cuda', args...)` instead.
self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
train: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\datasets\mineset\train\labels... 3530 images, 3 backgrounds, 0 corrupt: 100%|██████████| 3530/3530 [00:04<00:00, 707.48it/s]
train: New cache created: D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\datasets\mineset\train\labels.cache
val: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\datasets\mineset\valid\labels... 801 images, 0 backgrounds, 0 corrupt: 100%|██████████| 801/801 [00:01<00:00, 758.59it/s]
val: New cache created: D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_baseline\datasets\mineset\valid\labels.cache
Plotting labels to runs\ablation\030602basev2\baseline\labels.jpg...
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically...
optimizer: AdamW(lr=0.000526, momentum=0.9) with parameter groups 57 weight(decay=0.0), 64 weight(decay=0.0005), 63 bias(decay=0.0)
Image sizes 640 train, 640 val
Using 4 dataloader workers
Logging results to runs\ablation\030602basev2\baseline
Starting training for 100 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/100      2.29G      3.108      5.341      4.128         31        640: 100%|██████████| 221/221 [00:49<00:00,  4.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:06<00:00,  4.06it/s]
                   all        801        944      0.941     0.0229     0.0219    0.00624

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      2/100      2.24G      2.567      4.486      3.217         18        640: 100%|██████████| 221/221 [00:58<00:00,  3.75it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.31it/s]
                   all        801        944      0.226      0.228     0.0767     0.0447

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      3/100      2.25G      1.767       3.45      2.268         21        640: 100%|██████████| 221/221 [00:58<00:00,  3.79it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
                   all        801        944      0.178      0.381      0.149      0.104
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
4/100      2.26G      1.379      2.823      1.802         18        640: 100%|██████████| 221/221 [00:49<00:00,  4.50it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:06<00:00,  4.23it/s]
all        801        944      0.126      0.525      0.166      0.123

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      5/100      2.27G      1.184      2.442      1.576         22        640: 100%|██████████| 221/221 [00:49<00:00,  4.48it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.34it/s]
                   all        801        944      0.171      0.503      0.191      0.147

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      6/100      2.27G      1.078       2.22      1.449         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.40it/s]
                   all        801        944      0.225      0.487      0.221      0.172
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
7/100      2.29G      1.021      2.063      1.391         24        640: 100%|██████████| 221/221 [00:56<00:00,  3.92it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.62it/s]
all        801        944      0.307      0.444      0.281       0.23
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
8/100      2.31G     0.9593      1.945      1.339         16        640: 100%|██████████| 221/221 [00:56<00:00,  3.90it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.40it/s]
all        801        944      0.254      0.486      0.298      0.231

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      9/100      2.32G     0.9273      1.883      1.293         22        640: 100%|██████████| 221/221 [00:57<00:00,  3.87it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.44it/s]
                   all        801        944      0.305      0.507      0.335       0.26
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
10/100      2.32G     0.8951      1.791      1.268         21        640: 100%|██████████| 221/221 [00:56<00:00,  3.89it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.62it/s]
all        801        944      0.386       0.49      0.346      0.271

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     11/100      2.34G     0.8695      1.718      1.246         23        640: 100%|██████████| 221/221 [00:54<00:00,  4.09it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.55it/s]
                   all        801        944      0.473      0.495       0.41      0.331
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
12/100      2.36G     0.8406      1.659      1.223         26        640: 100%|██████████| 221/221 [00:57<00:00,  3.87it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.38it/s]
all        801        944      0.372      0.588      0.476      0.386

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     13/100      2.37G     0.8309      1.605      1.215         22        640: 100%|██████████| 221/221 [00:58<00:00,  3.80it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.49it/s]
                   all        801        944      0.421       0.54      0.505      0.416

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     14/100      2.37G     0.8221       1.54      1.199         18        640: 100%|██████████| 221/221 [00:56<00:00,  3.90it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:08<00:00,  3.13it/s]
                   all        801        944      0.585      0.602      0.582      0.475

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     15/100       2.4G     0.8042      1.475      1.189         18        640: 100%|██████████| 221/221 [00:44<00:00,  5.02it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.78it/s]
                   all        801        944      0.596      0.615      0.613      0.503
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
16/100       2.4G       0.79      1.408      1.169         22        640: 100%|██████████| 221/221 [00:56<00:00,  3.90it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:07<00:00,  3.26it/s]
all        801        944       0.65      0.625      0.663      0.558
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
17/100      2.42G     0.7845      1.352      1.165         20        640: 100%|██████████| 221/221 [00:47<00:00,  4.65it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.55it/s]
all        801        944      0.704      0.621      0.681      0.571

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     18/100      2.43G     0.7807      1.333      1.169         22        640: 100%|██████████| 221/221 [00:56<00:00,  3.91it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.55it/s]
                   all        801        944      0.654      0.633       0.69      0.574
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
19/100      2.44G     0.7654      1.262      1.153         22        640: 100%|██████████| 221/221 [00:48<00:00,  4.51it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.29it/s]
all        801        944      0.738       0.68       0.75      0.631
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
20/100      2.45G     0.7684      1.232      1.149         22        640: 100%|██████████| 221/221 [00:56<00:00,  3.88it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.69it/s]
all        801        944       0.68      0.717      0.761      0.638

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     21/100      2.47G     0.7594      1.195      1.139         22        640: 100%|██████████| 221/221 [00:56<00:00,  3.93it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.75it/s]
                   all        801        944      0.805      0.687      0.774      0.656
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
22/100      2.48G     0.7434      1.172      1.137         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.64it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.14it/s]
all        801        944      0.778      0.738      0.803      0.682
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
23/100      2.49G     0.7371      1.127      1.129         19        640: 100%|██████████| 221/221 [00:46<00:00,  4.74it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.48it/s]
all        801        944      0.856      0.713       0.81      0.687
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
24/100      2.52G     0.7358      1.116      1.123         27        640: 100%|██████████| 221/221 [00:51<00:00,  4.26it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.41it/s]
all        801        944      0.846      0.701      0.812      0.682
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
25/100      2.51G     0.7236      1.089      1.111         19        640: 100%|██████████| 221/221 [00:58<00:00,  3.75it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944       0.85      0.745      0.837      0.706
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
26/100      2.52G     0.7129      1.064      1.107         25        640: 100%|██████████| 221/221 [00:58<00:00,  3.75it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.89it/s]
all        801        944      0.891      0.748       0.84      0.714
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
27/100      2.54G     0.7068      1.039      1.096         23        640: 100%|██████████| 221/221 [01:02<00:00,  3.55it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.25it/s]
all        801        944      0.872      0.751      0.846      0.712
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
28/100      2.55G     0.7179      1.047      1.104         28        640: 100%|██████████| 221/221 [01:03<00:00,  3.45it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.36it/s]
all        801        944      0.889      0.734      0.844      0.718

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     29/100      2.56G     0.7112      1.017      1.098         30        640: 100%|██████████| 221/221 [01:03<00:00,  3.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.34it/s]
                   all        801        944      0.905      0.756      0.858      0.727

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     30/100      2.56G     0.7066     0.9973      1.103         20        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.908      0.755      0.853      0.723
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
31/100      2.59G     0.6992      1.001      1.098         21        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
all        801        944       0.92      0.783      0.871      0.742

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     32/100       2.6G     0.6764     0.9575      1.084         25        640: 100%|██████████| 221/221 [00:59<00:00,  3.73it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.66it/s]
                   all        801        944      0.902      0.773      0.866      0.743

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     33/100      2.61G     0.6803     0.9526      1.085         30        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
                   all        801        944      0.923      0.766      0.873      0.736

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     34/100      2.62G     0.6752     0.9466      1.084         18        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.26it/s]
                   all        801        944       0.92      0.797      0.881       0.75

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     35/100      2.64G     0.6683     0.9152      1.076         22        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
                   all        801        944       0.92      0.781      0.873      0.745

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     36/100      2.65G     0.6731     0.9111      1.074         13        640: 100%|██████████| 221/221 [01:04<00:00,  3.43it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
                   all        801        944      0.927      0.805      0.886      0.766
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
37/100      2.66G     0.6621     0.8883      1.068         25        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.17it/s]
all        801        944      0.916      0.803      0.887      0.756
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
38/100      2.67G     0.6572     0.8737      1.063         20        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
all        801        944      0.933      0.799      0.894       0.76
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
39/100      2.69G      0.657     0.8691      1.068         25        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.882      0.824      0.888      0.756

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     40/100       2.7G     0.6558     0.8648      1.063         26        640: 100%|██████████| 221/221 [01:06<00:00,  3.31it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
                   all        801        944      0.895      0.825      0.895      0.756

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     41/100      2.71G     0.6445     0.8475      1.055         22        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.92it/s]
                   all        801        944      0.909      0.816      0.896      0.765
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
42/100      2.71G     0.6462     0.8552      1.056         26        640: 100%|██████████| 221/221 [01:05<00:00,  3.39it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.919      0.813      0.894       0.76
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
43/100      2.74G     0.6463      0.835      1.062         25        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
all        801        944      0.928      0.815      0.902      0.771

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     44/100      2.75G     0.6371      0.829      1.056         24        640: 100%|██████████| 221/221 [01:02<00:00,  3.53it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.15it/s]
                   all        801        944      0.932      0.824      0.901       0.77

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     45/100      2.76G     0.6448     0.8282      1.053         21        640: 100%|██████████| 221/221 [01:02<00:00,  3.55it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.08it/s]
                   all        801        944      0.927      0.824      0.905      0.773
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
46/100      2.76G     0.6306     0.8093       1.05         27        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:07<00:00,  3.48it/s]
all        801        944      0.955       0.82      0.908      0.776

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     47/100      2.79G     0.6364     0.7984      1.045         24        640: 100%|██████████| 221/221 [00:50<00:00,  4.35it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
                   all        801        944      0.924      0.853      0.915      0.778
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
48/100       2.8G     0.6394     0.7944      1.052         21        640: 100%|██████████| 221/221 [01:06<00:00,  3.35it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.01it/s]
all        801        944      0.918      0.849      0.914      0.782
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
49/100      2.81G      0.633     0.7885      1.051         25        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.39it/s]
all        801        944      0.934      0.836      0.913      0.777
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
50/100      2.83G     0.6259     0.7868      1.046         19        640: 100%|██████████| 221/221 [01:05<00:00,  3.35it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:08<00:00,  3.02it/s]
all        801        944      0.946      0.832       0.92      0.786

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     51/100      2.84G     0.6303     0.7734       1.04         22        640: 100%|██████████| 221/221 [01:21<00:00,  2.70it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:24<00:00,  1.04it/s]
                   all        801        944      0.945      0.836      0.914      0.782

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     52/100      2.85G     0.6174     0.7514      1.037         23        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.04it/s]
                   all        801        944       0.94      0.833      0.913      0.788
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
53/100      2.86G     0.6145     0.7664      1.036         18        640: 100%|██████████| 221/221 [01:03<00:00,  3.47it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.29it/s]
all        801        944      0.923      0.844      0.912      0.781

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     54/100      2.88G     0.6214     0.7495      1.041         19        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.952      0.842      0.921       0.79
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
55/100      2.89G     0.6021     0.7571       1.03         32        640: 100%|██████████| 221/221 [01:04<00:00,  3.41it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
all        801        944      0.932      0.855      0.919      0.785

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     56/100       2.9G     0.6012     0.7249      1.031         28        640: 100%|██████████| 221/221 [01:04<00:00,  3.43it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.924      0.853      0.919      0.787
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
57/100      2.91G     0.6153     0.7376      1.033         20        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.26it/s]
all        801        944      0.933      0.857       0.92      0.789

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     58/100      2.91G     0.6038     0.7205      1.028         25        640: 100%|██████████| 221/221 [01:04<00:00,  3.43it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
                   all        801        944      0.946      0.851      0.921      0.788
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
59/100      2.94G     0.6034     0.7283      1.029         20        640: 100%|██████████| 221/221 [00:58<00:00,  3.78it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.92it/s]
all        801        944      0.936      0.859      0.926      0.795
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
60/100      2.95G     0.5996      0.712      1.024         17        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
all        801        944      0.939      0.861      0.927      0.798
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
61/100      2.96G     0.6002     0.7256      1.023         23        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.938      0.857      0.926      0.793
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
62/100      2.96G     0.5969     0.7152      1.024         21        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
all        801        944      0.951      0.854      0.924      0.793

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     63/100      2.99G     0.6041     0.7134      1.026         21        640: 100%|██████████| 221/221 [01:03<00:00,  3.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
                   all        801        944      0.946      0.855      0.921      0.789
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
64/100         3G     0.5894     0.7026      1.019         19        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.944      0.859      0.927      0.791
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
65/100      3.03G     0.5843     0.6943      1.015         24        640: 100%|██████████| 221/221 [01:02<00:00,  3.53it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.49it/s]
all        801        944      0.968      0.854      0.933      0.799
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
66/100      3.01G     0.5727     0.6814      1.011         19        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.938      0.869      0.931      0.803
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
67/100      3.04G     0.5899     0.6893      1.019         14        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.955      0.857      0.932      0.801
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
68/100      3.05G     0.5816     0.6843      1.018         21        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.08it/s]
all        801        944      0.958      0.861      0.932      0.799
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
69/100      3.06G     0.5767     0.6645      1.011         29        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.23it/s]
all        801        944      0.961      0.853       0.93      0.797

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     70/100      3.06G     0.5776     0.6803      1.012         23        640: 100%|██████████| 221/221 [00:57<00:00,  3.86it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.37it/s]
                   all        801        944      0.929      0.868      0.929      0.799

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     71/100      3.08G     0.5747     0.6684      1.011         28        640: 100%|██████████| 221/221 [01:04<00:00,  3.40it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.28it/s]
                   all        801        944      0.948      0.875      0.934      0.802
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
72/100       3.1G     0.5732     0.6595      1.018         16        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.14it/s]
all        801        944      0.954      0.871      0.936      0.802
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
73/100      3.12G     0.5724     0.6658      1.012         22        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.72it/s]
all        801        944       0.95      0.877      0.935      0.807
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
74/100      3.11G     0.5696     0.6591      1.009         20        640: 100%|██████████| 221/221 [01:02<00:00,  3.56it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.31it/s]
all        801        944       0.95      0.867      0.935      0.803

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     75/100      3.13G     0.5642     0.6533      1.005         20        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.83it/s]
                   all        801        944      0.945       0.88      0.936        0.8

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     76/100      3.15G      0.565     0.6467      1.007         22        640: 100%|██████████| 221/221 [01:24<00:00,  2.61it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.42it/s]
                   all        801        944      0.956      0.863      0.936      0.804

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     77/100      3.16G     0.5664     0.6461      1.003         29        640: 100%|██████████| 221/221 [01:03<00:00,  3.47it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:25<00:00,  1.03it/s]
                   all        801        944      0.953      0.872      0.936        0.8
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
78/100      3.16G     0.5578     0.6415      1.007         23        640: 100%|██████████| 221/221 [00:54<00:00,  4.05it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.56it/s]
all        801        944      0.955      0.882      0.938      0.807
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
79/100      3.18G     0.5708     0.6444       1.01         27        640: 100%|██████████| 221/221 [01:11<00:00,  3.09it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.30it/s]
all        801        944      0.926      0.896       0.94      0.807
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
80/100      3.19G     0.5563     0.6361      1.002         22        640: 100%|██████████| 221/221 [01:10<00:00,  3.13it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.37it/s]
all        801        944      0.958      0.883       0.94      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
81/100      3.21G     0.5524     0.6277      1.001         21        640: 100%|██████████| 221/221 [01:11<00:00,  3.09it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:24<00:00,  1.07it/s]
all        801        944      0.965      0.873      0.938      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
82/100      3.21G     0.5583     0.6314      1.003         19        640: 100%|██████████| 221/221 [01:11<00:00,  3.10it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:34<00:00,  1.33s/it]
all        801        944      0.957      0.872      0.939      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
83/100      3.24G     0.5629      0.641      1.007         20        640: 100%|██████████| 221/221 [00:59<00:00,  3.75it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.35it/s]
all        801        944      0.948      0.878       0.94      0.807
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
84/100      3.24G     0.5432     0.6064     0.9989         24        640: 100%|██████████| 221/221 [01:15<00:00,  2.91it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:36<00:00,  1.40s/it]
all        801        944      0.954      0.878      0.942      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
85/100      3.26G     0.5495     0.6245      1.001         24        640: 100%|██████████| 221/221 [01:31<00:00,  2.42it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.87it/s]
all        801        944      0.953      0.877      0.944      0.812
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
86/100      3.26G      0.536     0.6101     0.9991         13        640: 100%|██████████| 221/221 [01:03<00:00,  3.48it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.77it/s]
all        801        944      0.951      0.889      0.944      0.811

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     87/100      3.28G     0.5467      0.611      1.003         27        640: 100%|██████████| 221/221 [01:03<00:00,  3.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.32it/s]
                   all        801        944      0.948       0.89      0.942       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     88/100       3.3G     0.5436     0.6123     0.9966         17        640: 100%|██████████| 221/221 [01:02<00:00,  3.54it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.29it/s]
                   all        801        944      0.963      0.873      0.941       0.81
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
89/100      3.31G     0.5388     0.5943      0.993         18        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.85it/s]
all        801        944      0.946      0.877      0.939      0.811
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
90/100      3.31G     0.5373     0.6018     0.9935         23        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.36it/s]
all        801        944      0.949      0.884      0.942      0.812
Closing dataloader mosaic
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
91/100      3.33G     0.5088     0.3912     0.9394         12        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.45it/s]
all        801        944       0.95      0.885      0.943      0.815
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
92/100      3.33G     0.5016     0.3807     0.9394         12        640: 100%|██████████| 221/221 [01:10<00:00,  3.14it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:27<00:00,  1.07s/it]
all        801        944      0.953      0.889      0.944      0.813
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
93/100      3.36G     0.5016     0.3711     0.9325         12        640: 100%|██████████| 221/221 [01:06<00:00,  3.34it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:21<00:00,  1.23it/s]
all        801        944      0.963      0.885      0.946      0.814

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     94/100      3.36G     0.4996     0.3733     0.9344         12        640: 100%|██████████| 221/221 [01:07<00:00,  3.26it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:30<00:00,  1.17s/it]
                   all        801        944      0.949       0.89      0.946      0.813
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
95/100      3.36G     0.4903     0.3704     0.9317         10        640: 100%|██████████| 221/221 [01:05<00:00,  3.36it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.42it/s]
all        801        944      0.958      0.887      0.945      0.818

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     96/100      3.39G     0.4901     0.3635     0.9307         15        640: 100%|██████████| 221/221 [01:09<00:00,  3.17it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.30it/s]
                   all        801        944       0.96      0.883      0.946      0.814

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     97/100      3.39G     0.4863     0.3634     0.9273         12        640: 100%|██████████| 221/221 [01:09<00:00,  3.18it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:19<00:00,  1.34it/s]
                   all        801        944      0.947      0.887      0.947      0.816

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     98/100      3.39G     0.4792     0.3591     0.9253         10        640: 100%|██████████| 221/221 [01:04<00:00,  3.40it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.77it/s]
                   all        801        944       0.94      0.901      0.948      0.819
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
99/100      3.43G     0.4825     0.3606     0.9217         12        640: 100%|██████████| 221/221 [01:05<00:00,  3.39it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.87it/s]
all        801        944      0.941      0.896      0.948      0.818

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    100/100      3.42G     0.4797     0.3598     0.9262         10        640: 100%|██████████| 221/221 [01:36<00:00,  2.30it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.76it/s]
                   all        801        944       0.94      0.897      0.948       0.82

100 epochs completed in 2.163 hours.
Optimizer stripped from runs\ablation\030602basev2\baseline\weights\last.pt, 6.3MB
Optimizer stripped from runs\ablation\030602basev2\baseline\weights\best.pt, 6.3MB

Validating runs\ablation\030602basev2\baseline\weights\best.pt...
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
YOLOv8n summary (fused): 168 layers, 3008573 parameters, 0 gradients, 8.1 GFLOPs
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.81it/s]
all        801        944       0.94      0.897      0.947       0.82
Green Light        801        122      0.858      0.694      0.801       0.46
Red Light        801        108      0.852      0.691      0.787      0.466
Speed Limit 100        801         52      0.942      0.939      0.982       0.89
Speed Limit 110        801         17      0.851          1      0.995       0.93
Speed Limit 120        801         60      0.967      0.968      0.992      0.922
Speed Limit 20        801         56      0.989      0.982      0.989      0.897
Speed Limit 30        801         74      0.988      0.959      0.971      0.911
Speed Limit 40        801         55      0.966      0.927      0.979      0.867
Speed Limit 50        801         71      0.969      0.875      0.968      0.848
Speed Limit 60        801         76      0.979      0.908      0.964      0.866
Speed Limit 70        801         78      0.991      0.962      0.984      0.898
Speed Limit 80        801         56      0.942      0.911      0.968      0.851
Speed Limit 90        801         38      0.876      0.743      0.887      0.736
Stop        801         81      0.992          1      0.995      0.933
Speed: 0.5ms preprocess, 5.1ms inference, 0.0ms loss, 2.9ms postprocess per image
Results saved to runs\ablation\030602basev2\baseline

======================================================================
✅ 实验 [BASELINE] 训练完成!
======================================================================
📁 结果保存: runs/ablation/030602basev2/baseline/
📊 训练曲线: runs/ablation/030602basev2/baseline/results.png
🏆 最佳模型: runs/ablation/030602basev2/baseline/weights/best.pt

📈 训练结果摘要:
mAP@0.5      : 0.9473
mAP@0.5:0.95 : 0.8197
Precision    : 0.9401
Recall       : 0.8972
======================================================================

进程已结束，退出代码为 0
