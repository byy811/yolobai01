D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\.venv\Scripts\python.exe D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\trainfinal.py
======================================================================
🚀 开始消融实验: WIOU
======================================================================

✅ 当前实验使用 WIoU v3 损失!
请确保 loss.py 中的修改如下:
   ----------------------------------------
在 BboxLoss.forward() 中:
❌ 注释: # iou = bbox_iou(..., CIoU=True)
❌ 注释: # loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
✅ 使用: loss_wiou = bbox_wiou(pred_bboxes[fg_mask], target_bboxes[fg_mask], scale=True)
✅ 使用: loss_iou = (loss_wiou * weight.squeeze(-1)).sum() / target_scores_sum
   ----------------------------------------
按回车键确认已修改loss.py...

📦 加载模型: YOLOv8n (标准版)

======================================================================
⏰ 开始训练...
======================================================================

New https://pypi.org/project/ultralytics/8.4.21 available 😃 Update with 'pip install -U ultralytics'
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
engine\trainer: task=detect, mode=train, model=yolov8n.yaml, data=traffic_sign.yaml, epochs=100, time=None, patience=50, batch=16, imgsz=640, save=True, save_period=-1, cache=False, device=0, workers=4, project=runs/ablation/030602, name=wiou, exist_ok=False, pretrained=True, optimizer=auto, verbose=True, seed=0, deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=10, resume=False, amp=True, fraction=1.0, profile=False, freeze=None, multi_scale=False, overlap_mask=True, mask_ratio=4, dropout=0.0, val=True, split=val, save_json=False, save_hybrid=False, conf=None, iou=0.7, max_det=300, half=False, dnn=False, plots=True, source=None, vid_stride=1, stream_buffer=False, visualize=False, augment=False, agnostic_nms=False, classes=None, retina_masks=False, embed=None, show=False, save_frames=False, save_txt=False, save_conf=False, save_crop=False, show_labels=True, show_conf=True, show_boxes=True, line_width=None, format=torchscript, keras=False, optimize=False, int8=False, dynamic=False, simplify=False, opset=None, workspace=4, nms=False, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, box=7.5, cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, label_smoothing=0.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0, auto_augment=randaugment, erasing=0.4, crop_fraction=1.0, cfg=None, tracker=botsort.yaml, save_dir=runs\ablation\030602\wiou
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
Downloading https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.pt to 'yolov8n.pt'...
100%|██████████| 6.23M/6.23M [00:00<00:00, 9.40MB/s]
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\yolo19resource\ultralytics\utils\checks.py:639: FutureWarning: `torch.cuda.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('cuda', args...)` instead.
with torch.cuda.amp.autocast(True):
D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\yolo19resource\ultralytics\engine\trainer.py:271: FutureWarning: `torch.cuda.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('cuda', args...)` instead.
self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
AMP: checks passed ✅
train: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\datasets\mineset\train\labels... 3530 images, 3 backgrounds, 0 corrupt: 100%|██████████| 3530/3530 [00:04<00:00, 741.52it/s]
train: New cache created: D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\datasets\mineset\train\labels.cache
val: Scanning D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\datasets\mineset\valid\labels... 801 images, 0 backgrounds, 0 corrupt: 100%|██████████| 801/801 [00:01<00:00, 715.47it/s]
val: New cache created: D:\c_d\d_app\d_cod_tool\jetbrain_fil\pycharm_fil\26\0307\yolo_yang_wiou\datasets\mineset\valid\labels.cache
Plotting labels to runs\ablation\030602\wiou\labels.jpg...
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically...
optimizer: AdamW(lr=0.000526, momentum=0.9) with parameter groups 57 weight(decay=0.0), 64 weight(decay=0.0005), 63 bias(decay=0.0)
Image sizes 640 train, 640 val
Using 4 dataloader workers
Logging results to runs\ablation\030602\wiou
Starting training for 100 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/100      2.29G      2.636       5.27      4.087         31        640: 100%|██████████| 221/221 [00:51<00:00,  4.31it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:07<00:00,  3.71it/s]
                   all        801        944      0.744     0.0519      0.036     0.0124

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      2/100      2.24G      2.159      4.376       3.11         18        640: 100%|██████████| 221/221 [00:44<00:00,  5.01it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.84it/s]
                   all        801        944      0.317      0.252     0.0835     0.0489

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      3/100      2.25G      1.385      3.447      2.235         21        640: 100%|██████████| 221/221 [00:44<00:00,  4.93it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.92it/s]
                   all        801        944      0.197       0.39      0.149      0.108

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      4/100      2.26G      1.001      2.813      1.771         18        640: 100%|██████████| 221/221 [00:43<00:00,  5.10it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.82it/s]
                   all        801        944        0.2      0.439      0.173      0.132
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
5/100      2.27G     0.8256      2.429      1.552         22        640: 100%|██████████| 221/221 [00:43<00:00,  5.11it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.82it/s]
all        801        944      0.281      0.473      0.226      0.175
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
6/100      2.27G     0.7386      2.196      1.441         20        640: 100%|██████████| 221/221 [00:43<00:00,  5.12it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.98it/s]
all        801        944      0.304      0.438      0.258      0.201
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
7/100      2.29G     0.6871      2.049       1.39         24        640: 100%|██████████| 221/221 [00:55<00:00,  3.96it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.00it/s]
all        801        944      0.218      0.464      0.281      0.226

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      8/100      2.31G     0.6335      1.931      1.337         16        640: 100%|██████████| 221/221 [01:01<00:00,  3.62it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.16it/s]
                   all        801        944      0.268      0.464      0.334      0.265

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      9/100      2.32G     0.6124      1.871      1.301         22        640: 100%|██████████| 221/221 [01:04<00:00,  3.45it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
                   all        801        944      0.272      0.486      0.343      0.271
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
10/100      2.32G     0.5792      1.769      1.274         21        640: 100%|██████████| 221/221 [00:59<00:00,  3.68it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
all        801        944      0.341      0.438      0.397      0.308
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
11/100      2.34G     0.5566      1.695       1.25         23        640: 100%|██████████| 221/221 [01:07<00:00,  3.27it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.29it/s]
all        801        944      0.398      0.534      0.457      0.372
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
12/100      2.36G     0.5286      1.624      1.229         26        640: 100%|██████████| 221/221 [01:05<00:00,  3.39it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.12it/s]
all        801        944      0.452      0.497      0.511       0.42
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
13/100      2.37G      0.525      1.568      1.216         22        640: 100%|██████████| 221/221 [01:00<00:00,  3.66it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.24it/s]
all        801        944      0.474      0.562      0.551      0.449
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
14/100      2.37G     0.5126       1.51      1.208         18        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
all        801        944      0.595      0.589      0.605       0.49
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
15/100       2.4G     0.5019      1.446      1.197         18        640: 100%|██████████| 221/221 [00:58<00:00,  3.79it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.44it/s]
all        801        944      0.631      0.608      0.661      0.536

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     16/100       2.4G     0.4831      1.357      1.174         22        640: 100%|██████████| 221/221 [01:01<00:00,  3.61it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.55it/s]
                   all        801        944      0.686      0.634      0.698      0.582
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
17/100      2.42G     0.4753      1.315      1.168         20        640: 100%|██████████| 221/221 [01:04<00:00,  3.43it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
all        801        944      0.706      0.684      0.735      0.604
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
18/100      2.43G     0.4747      1.278      1.175         22        640: 100%|██████████| 221/221 [00:59<00:00,  3.71it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.36it/s]
all        801        944      0.711      0.668      0.738      0.622

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     19/100      2.44G     0.4576      1.216      1.158         22        640: 100%|██████████| 221/221 [01:09<00:00,  3.16it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.84it/s]
                   all        801        944      0.817      0.676      0.767      0.636

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     20/100      2.45G     0.4624      1.196      1.154         22        640: 100%|██████████| 221/221 [00:58<00:00,  3.75it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.61it/s]
                   all        801        944      0.758      0.694      0.755      0.635

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     21/100      2.47G     0.4584      1.154      1.145         22        640: 100%|██████████| 221/221 [01:12<00:00,  3.04it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.48it/s]
                   all        801        944      0.671      0.706      0.736      0.612
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
22/100      2.48G      0.443      1.123      1.137         22        640: 100%|██████████| 221/221 [01:08<00:00,  3.24it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.97it/s]
all        801        944      0.842      0.719       0.81      0.677
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
23/100      2.49G     0.4306      1.079      1.128         19        640: 100%|██████████| 221/221 [01:01<00:00,  3.58it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944       0.86      0.747      0.844      0.706
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
24/100      2.52G     0.4308      1.075      1.125         27        640: 100%|██████████| 221/221 [01:07<00:00,  3.25it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
all        801        944      0.825       0.73      0.815       0.69

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     25/100      2.51G      0.418      1.064      1.112         19        640: 100%|██████████| 221/221 [01:02<00:00,  3.53it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.872      0.765      0.846      0.717

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     26/100      2.52G     0.4109       1.03      1.113         25        640: 100%|██████████| 221/221 [01:04<00:00,  3.44it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.78it/s]
                   all        801        944      0.865      0.776      0.857      0.715

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     27/100      2.54G     0.4105      1.008        1.1         23        640: 100%|██████████| 221/221 [01:00<00:00,  3.65it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.05it/s]
                   all        801        944      0.886      0.786      0.865      0.732

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     28/100      2.55G     0.4114      1.011      1.101         28        640: 100%|██████████| 221/221 [01:04<00:00,  3.41it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.41it/s]
                   all        801        944      0.857      0.798      0.869      0.734
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
29/100      2.56G     0.4103     0.9761      1.098         30        640: 100%|██████████| 221/221 [01:03<00:00,  3.50it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.62it/s]
all        801        944      0.872      0.786      0.868      0.735
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
30/100      2.56G      0.407      0.959      1.104         20        640: 100%|██████████| 221/221 [01:05<00:00,  3.35it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.99it/s]
all        801        944      0.839      0.764      0.839      0.707
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
31/100      2.59G     0.4033     0.9689      1.101         21        640: 100%|██████████| 221/221 [01:08<00:00,  3.25it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.89it/s]
all        801        944      0.924      0.772      0.873      0.735
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
32/100       2.6G     0.3839     0.9194      1.087         25        640: 100%|██████████| 221/221 [01:12<00:00,  3.05it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.33it/s]
all        801        944      0.916      0.786       0.88      0.744

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     33/100      2.61G     0.3899     0.9241      1.089         30        640: 100%|██████████| 221/221 [00:51<00:00,  4.28it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.35it/s]
                   all        801        944      0.892      0.808      0.884      0.742

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     34/100      2.62G     0.3795     0.9108      1.083         18        640: 100%|██████████| 221/221 [01:03<00:00,  3.51it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.10it/s]
                   all        801        944      0.906      0.801      0.893      0.757
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
35/100      2.64G     0.3786     0.8874      1.078         22        640: 100%|██████████| 221/221 [01:06<00:00,  3.35it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.00it/s]
all        801        944      0.893      0.821      0.888      0.752
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
36/100      2.65G     0.3787     0.8853      1.074         13        640: 100%|██████████| 221/221 [01:05<00:00,  3.37it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.929      0.819      0.893       0.75
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
37/100      2.66G     0.3765       0.86      1.073         25        640: 100%|██████████| 221/221 [00:58<00:00,  3.79it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.60it/s]
all        801        944      0.904      0.836      0.897      0.765

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     38/100      2.66G     0.3668     0.8523      1.062         20        640: 100%|██████████| 221/221 [00:59<00:00,  3.75it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.27it/s]
                   all        801        944      0.901      0.832      0.904      0.761
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
39/100      2.69G     0.3685      0.852      1.068         25        640: 100%|██████████| 221/221 [00:58<00:00,  3.75it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.909      0.824      0.895      0.754
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
40/100       2.7G     0.3666     0.8448      1.061         26        640: 100%|██████████| 221/221 [01:03<00:00,  3.46it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.20it/s]
all        801        944       0.94      0.819      0.904       0.77
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
41/100      2.71G     0.3527     0.8157      1.054         22        640: 100%|██████████| 221/221 [01:04<00:00,  3.40it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.18it/s]
all        801        944      0.931      0.821      0.905      0.763

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     42/100      2.71G     0.3563     0.8272      1.059         26        640: 100%|██████████| 221/221 [01:05<00:00,  3.38it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.86it/s]
                   all        801        944      0.927      0.815      0.904      0.766
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
43/100      2.74G     0.3589     0.8135      1.065         25        640: 100%|██████████| 221/221 [01:07<00:00,  3.29it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.96it/s]
all        801        944      0.904      0.842      0.911      0.772

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     44/100      2.75G     0.3473     0.8028      1.056         24        640: 100%|██████████| 221/221 [01:14<00:00,  2.97it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.84it/s]
                   all        801        944      0.911      0.835      0.908      0.768

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     45/100      2.76G      0.356     0.8045      1.058         21        640: 100%|██████████| 221/221 [01:01<00:00,  3.57it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.91it/s]
                   all        801        944      0.949      0.823      0.916      0.777
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
46/100      2.76G      0.344      0.791      1.049         27        640: 100%|██████████| 221/221 [01:17<00:00,  2.86it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.19it/s]
all        801        944      0.917      0.863      0.919      0.779

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     47/100      2.79G      0.352      0.776      1.048         24        640: 100%|██████████| 221/221 [01:00<00:00,  3.63it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.17it/s]
                   all        801        944      0.941      0.845      0.921      0.783

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     48/100       2.8G     0.3444     0.7719      1.049         21        640: 100%|██████████| 221/221 [01:03<00:00,  3.50it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.92it/s]
                   all        801        944      0.939      0.833      0.921      0.778
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
49/100      2.81G     0.3448     0.7643       1.05         25        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.01it/s]
all        801        944       0.92      0.859      0.923      0.779

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     50/100      2.83G     0.3433     0.7614      1.049         19        640: 100%|██████████| 221/221 [00:56<00:00,  3.93it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.26it/s]
                   all        801        944      0.939      0.844      0.923      0.783

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     51/100      2.84G     0.3392     0.7544      1.039         22        640: 100%|██████████| 221/221 [00:59<00:00,  3.73it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.95it/s]
                   all        801        944      0.934      0.846      0.928      0.785
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
52/100      2.85G     0.3299     0.7308      1.037         23        640: 100%|██████████| 221/221 [01:05<00:00,  3.39it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.37it/s]
all        801        944      0.931       0.85      0.926      0.787
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
53/100      2.86G     0.3245     0.7478      1.035         18        640: 100%|██████████| 221/221 [00:59<00:00,  3.73it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.98it/s]
all        801        944       0.92      0.857      0.929      0.789

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     54/100      2.88G     0.3363      0.733       1.04         19        640: 100%|██████████| 221/221 [01:04<00:00,  3.42it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.60it/s]
                   all        801        944      0.969      0.851      0.931       0.79
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
55/100      2.89G     0.3258     0.7337      1.031         32        640: 100%|██████████| 221/221 [01:02<00:00,  3.51it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:10<00:00,  2.44it/s]
all        801        944      0.945      0.848      0.929      0.789

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     56/100       2.9G     0.3177     0.7116      1.031         28        640: 100%|██████████| 221/221 [00:58<00:00,  3.80it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.12it/s]
                   all        801        944      0.943      0.849      0.929      0.788
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
57/100      2.91G     0.3273     0.7134      1.033         20        640: 100%|██████████| 221/221 [01:05<00:00,  3.39it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.21it/s]
all        801        944      0.964      0.839      0.932      0.796
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
58/100      2.91G     0.3242     0.7035      1.031         25        640: 100%|██████████| 221/221 [01:02<00:00,  3.55it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.69it/s]
all        801        944      0.952      0.866      0.935       0.79
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
59/100      2.94G     0.3187     0.7028      1.028         20        640: 100%|██████████| 221/221 [01:01<00:00,  3.58it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:28<00:00,  1.10s/it]
all        801        944      0.957      0.853      0.937      0.797

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     60/100      2.95G     0.3243     0.6918      1.025         17        640: 100%|██████████| 221/221 [01:10<00:00,  3.12it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.50it/s]
                   all        801        944      0.948      0.849      0.933      0.795

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     61/100      2.96G     0.3179     0.7037      1.026         23        640: 100%|██████████| 221/221 [01:10<00:00,  3.15it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.97it/s]
                   all        801        944       0.96      0.863      0.936      0.795
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
62/100      2.96G      0.319     0.7032      1.026         21        640: 100%|██████████| 221/221 [01:09<00:00,  3.20it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.62it/s]
all        801        944      0.929      0.868      0.936      0.798

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     63/100      2.99G     0.3196     0.6935      1.025         21        640: 100%|██████████| 221/221 [01:09<00:00,  3.16it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.69it/s]
                   all        801        944      0.972      0.845      0.939      0.801

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     64/100         3G     0.3057     0.6763      1.019         19        640: 100%|██████████| 221/221 [01:14<00:00,  2.95it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.30it/s]
                   all        801        944      0.937      0.877      0.941      0.799

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     65/100      3.03G     0.3089     0.6752      1.018         24        640: 100%|██████████| 221/221 [01:13<00:00,  3.02it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.50it/s]
                   all        801        944      0.953      0.853      0.938      0.797

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     66/100      3.01G     0.2959     0.6628      1.011         19        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.85it/s]
                   all        801        944      0.955      0.857      0.941      0.802

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     67/100      3.04G     0.3099     0.6636       1.02         14        640: 100%|██████████| 221/221 [01:06<00:00,  3.33it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:14<00:00,  1.74it/s]
                   all        801        944      0.938      0.872      0.944      0.804

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     68/100      3.05G     0.2992     0.6698      1.016         21        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.70it/s]
                   all        801        944      0.969      0.859      0.941      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
69/100      3.06G     0.2945     0.6447      1.008         29        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.71it/s]
all        801        944      0.951      0.881      0.944      0.804

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     70/100      3.06G     0.3051     0.6648      1.013         23        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:06<00:00,  3.92it/s]
                   all        801        944      0.961      0.862      0.941      0.803
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
71/100      3.08G     0.2977     0.6491      1.011         28        640: 100%|██████████| 221/221 [01:01<00:00,  3.60it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.38it/s]
all        801        944       0.96      0.879      0.946      0.804

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     72/100       3.1G      0.293     0.6439      1.015         16        640: 100%|██████████| 221/221 [01:04<00:00,  3.41it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:23<00:00,  1.12it/s]
                   all        801        944      0.972      0.862      0.949      0.802
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
73/100      3.12G     0.2986     0.6474      1.014         22        640: 100%|██████████| 221/221 [01:07<00:00,  3.25it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.99it/s]
all        801        944      0.956      0.881      0.947       0.81

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     74/100      3.11G     0.2928     0.6431      1.008         20        640: 100%|██████████| 221/221 [01:09<00:00,  3.20it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.48it/s]
                   all        801        944      0.946      0.879       0.95      0.806
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
75/100      3.13G     0.2906     0.6346      1.007         20        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:30<00:00,  1.17s/it]
all        801        944       0.96      0.871      0.947      0.805

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     76/100      3.15G     0.2942     0.6344      1.009         22        640: 100%|██████████| 221/221 [01:07<00:00,  3.29it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.70it/s]
                   all        801        944      0.933      0.893      0.949      0.808
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
77/100      3.16G     0.2909     0.6272      1.004         29        640: 100%|██████████| 221/221 [01:08<00:00,  3.23it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.63it/s]
all        801        944      0.945      0.889      0.947      0.809
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
78/100      3.16G     0.2858     0.6255      1.007         23        640: 100%|██████████| 221/221 [00:46<00:00,  4.78it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.15it/s]
all        801        944      0.967      0.869      0.947      0.808

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     79/100      3.18G      0.295     0.6256       1.01         27        640: 100%|██████████| 221/221 [00:48<00:00,  4.56it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.84it/s]
                   all        801        944      0.955      0.873      0.949      0.811
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
80/100       3.2G      0.286      0.625      1.005         22        640: 100%|██████████| 221/221 [00:43<00:00,  5.14it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.80it/s]
all        801        944      0.977      0.865       0.95      0.811

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     81/100      3.21G     0.2867     0.6173      1.003         21        640: 100%|██████████| 221/221 [00:43<00:00,  5.10it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.66it/s]
                   all        801        944      0.953      0.898      0.949      0.809

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     82/100      3.21G     0.2861     0.6167      1.004         19        640: 100%|██████████| 221/221 [00:43<00:00,  5.13it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.87it/s]
                   all        801        944      0.943      0.894      0.951       0.81
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
83/100      3.24G     0.2857     0.6196      1.005         20        640: 100%|██████████| 221/221 [00:43<00:00,  5.11it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:06<00:00,  4.17it/s]
all        801        944      0.939      0.907      0.953      0.813

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     84/100      3.24G     0.2732      0.595     0.9984         24        640: 100%|██████████| 221/221 [00:58<00:00,  3.80it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:17<00:00,  1.51it/s]
                   all        801        944      0.958      0.888      0.954      0.816

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     85/100      3.26G     0.2801     0.6076     0.9994         24        640: 100%|██████████| 221/221 [01:07<00:00,  3.29it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.32it/s]
                   all        801        944      0.962      0.896      0.955      0.817
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
86/100      3.26G     0.2665     0.5941      0.997         13        640: 100%|██████████| 221/221 [00:59<00:00,  3.73it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:18<00:00,  1.41it/s]
all        801        944      0.941      0.913      0.954      0.815
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
87/100      3.28G     0.2778     0.5982      1.002         27        640: 100%|██████████| 221/221 [01:04<00:00,  3.40it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:16<00:00,  1.53it/s]
all        801        944      0.954      0.896      0.952      0.813
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
88/100       3.3G     0.2791     0.5987     0.9977         17        640: 100%|██████████| 221/221 [00:57<00:00,  3.83it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:20<00:00,  1.26it/s]
all        801        944      0.929      0.902      0.951      0.814

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     89/100      3.31G     0.2712     0.5798     0.9926         18        640: 100%|██████████| 221/221 [01:00<00:00,  3.67it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.87it/s]
                   all        801        944      0.955        0.9      0.953      0.817
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
90/100      3.31G     0.2705     0.5905     0.9943         23        640: 100%|██████████| 221/221 [02:34<00:00,  1.43it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:22<00:00,  1.16it/s]
all        801        944      0.967      0.893      0.953      0.815
Closing dataloader mosaic
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
91/100      3.33G     0.2386     0.3789     0.9432         12        640: 100%|██████████| 221/221 [00:56<00:00,  3.90it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.28it/s]
all        801        944      0.951      0.903      0.952      0.817
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
92/100      3.33G     0.2264     0.3683     0.9415         12        640: 100%|██████████| 221/221 [01:16<00:00,  2.90it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.11it/s]
all        801        944      0.962      0.908      0.954      0.817

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     93/100      3.36G     0.2219     0.3609     0.9331         12        640: 100%|██████████| 221/221 [01:08<00:00,  3.24it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:15<00:00,  1.70it/s]
                   all        801        944      0.963      0.903      0.955      0.818
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
94/100      3.36G     0.2225       0.36     0.9358         12        640: 100%|██████████| 221/221 [00:54<00:00,  4.02it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:09<00:00,  2.62it/s]
all        801        944       0.96      0.893      0.953      0.814
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
95/100      3.36G     0.2201     0.3549     0.9352         10        640: 100%|██████████| 221/221 [00:55<00:00,  3.97it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:12<00:00,  2.15it/s]
all        801        944      0.964      0.899      0.955      0.819
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
96/100      3.39G     0.2197     0.3503     0.9335         15        640: 100%|██████████| 221/221 [00:57<00:00,  3.83it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:11<00:00,  2.36it/s]
all        801        944      0.963      0.901      0.954       0.82

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     97/100      3.39G     0.2189      0.351     0.9322         12        640: 100%|██████████| 221/221 [00:47<00:00,  4.68it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.73it/s]
                   all        801        944      0.964      0.902      0.955      0.819
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
98/100      3.39G     0.2133     0.3463     0.9255         10        640: 100%|██████████| 221/221 [00:45<00:00,  4.83it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:07<00:00,  3.47it/s]
all        801        944      0.966      0.902      0.955      0.823
0%|          | 0/221 [00:00<?, ?it/s]
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
99/100      3.43G     0.2149     0.3486     0.9245         12        640: 100%|██████████| 221/221 [00:43<00:00,  5.13it/s]
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:08<00:00,  3.19it/s]
all        801        944      0.969      0.899      0.953      0.822

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
    100/100      3.42G     0.2102      0.345     0.9247         10        640: 100%|██████████| 221/221 [00:43<00:00,  5.14it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:13<00:00,  1.97it/s]
                   all        801        944      0.964      0.904      0.955      0.822

100 epochs completed in 2.116 hours.
Optimizer stripped from runs\ablation\030602\wiou\weights\last.pt, 6.3MB
Optimizer stripped from runs\ablation\030602\wiou\weights\best.pt, 6.3MB

Validating runs\ablation\030602\wiou\weights\best.pt...
Ultralytics YOLOv8.1.19 🚀 Python-3.10.11 torch-2.7.1+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
YOLOv8n summary (fused): 168 layers, 3008573 parameters, 0 gradients, 8.1 GFLOPs
Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 26/26 [00:05<00:00,  4.37it/s]
all        801        944      0.965      0.902      0.955      0.823
Green Light        801        122      0.879      0.718      0.819      0.483
Red Light        801        108      0.857      0.648      0.797      0.484
Speed Limit 100        801         52       0.98      0.962      0.991      0.876
Speed Limit 110        801         17      0.954          1      0.995      0.916
Speed Limit 120        801         60      0.983       0.97      0.993      0.914
Speed Limit 20        801         56      0.999      0.982      0.987      0.861
Speed Limit 30        801         74      0.986      0.958      0.979      0.918
Speed Limit 40        801         55          1      0.941      0.977      0.873
Speed Limit 50        801         71      0.984      0.861      0.975      0.876
Speed Limit 60        801         76      0.986        0.9      0.968      0.874
Speed Limit 70        801         78      0.976      0.962      0.985      0.905
Speed Limit 80        801         56       0.97      0.929      0.983      0.875
Speed Limit 90        801         38      0.972      0.816      0.921      0.747
Stop        801         81      0.988      0.987      0.995      0.921
Speed: 0.4ms preprocess, 3.2ms inference, 0.0ms loss, 0.9ms postprocess per image
Results saved to runs\ablation\030602\wiou

======================================================================
✅ 实验 [WIOU] 训练完成!
======================================================================
📁 结果保存: runs/ablation/030602/wiou/
📊 训练曲线: runs/ablation/030602/wiou/results.png
🏆 最佳模型: runs/ablation/030602/wiou/weights/best.pt

📈 训练结果摘要:
mAP@0.5      : 0.9546
mAP@0.5:0.95 : 0.8231
Precision    : 0.9653
Recall       : 0.9023
======================================================================

进程已结束，退出代码为 0
