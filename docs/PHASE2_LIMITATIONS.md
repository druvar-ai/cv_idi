# Phase 2 Limitations, Risks & Licensing Constraints

1. **DeepPCB Domain Specificity:**
   - DeepPCB consists of `640 x 640` pre-thresholded linear-scan CCD crops (~48 px/mm) with synthesized defect instances on tested boards. Models trained solely on DeepPCB require domain-matched imagery or fine-tuning before deployment on raw RGB camera feeds with specular glare or varying solder-mask colors.
2. **Absence of Pixel-Level Ground-Truth Masks:**
   - DeepPCB provides axis-aligned bounding boxes only, not pixel segmentation masks. Therefore, PatchCore **pixel-level AUROC** and **AUPRO** cannot be directly computed; localization quality is evaluated via bounding-box peak-hit rate and inside-box vs. background anomaly intensity ratio.
3. **PatchCore Cross-Board Generalization vs. Reference-Based Inspection:**
   - Because PatchCore operates without a paired golden template, novel copper trace layouts on completely unseen boards can elevate anomaly scores (`normal_board_fpr` is non-zero compared to paired template subtraction). In **Hybrid** mode, pairing PatchCore with Classical subtraction and YOLO11 resolves this trade-off.
4. **PCBA Deep Learning Data Insufficiency (PCBA PatchCore & Siamese):**
   - As verified in `docs/PHASE2_DATASET_AUDIT.md`, the Enics/NanoNets PCBA dataset contains only **1** defect-free reference template board (`template_pcba_01.jpg`) and **1** annotated defective board pair (`test_pcba_01_defective.jpg`). Neither PCBA PatchCore nor a Siamese component comparator is trained or claimed complete; both remain cleanly architected extension interfaces in `app/models/pcba_extensions.py` pending a multi-board PCBA dataset.
5. **Licensing Constraints (Ultralytics AGPL-3.0):**
   - `ultralytics` (`8.4.239`) is licensed under **AGPL-3.0**. Academic use does not exempt AGPL-3.0 source-disclosure obligations when distributing or hosting a network application (such as Streamlit). Full source disclosure in the public GitHub repository (`NOTICE` + AGPL-3.0 compliance) and optional ONNX exports (`onnxruntime`, MIT) are provided.
6. **Hardware / Memory Constraints on WSL2:**
   - Fitting PatchCore on `1,236,800` patches in a 7.6 GB WSL2 VM requires `float16` feature storage and two-stage hierarchical greedy coreset subsampling to avoid host memory exhaustion.
