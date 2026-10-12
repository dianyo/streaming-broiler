# Data artifacts

All contents except this file are ignored by Git. The remote pipeline produces:

```text
raw/big-broiler/{annotations,videos,dataset_manifest.csv}
prepared/{manifest.json,label_schema.json,filtering_report.json,sequences/*.npz}
features_dinov3/{manifest.json,label_schema.json,sequences/*.npz,features/*.npy}
tracking/{tracking_manifest.json,seqmap.txt,gt/BROILER-test,detections,trackers/BROILER-test}
```

Absolute raw roots can be overridden with `--raw-root` when moving data. Sequence/feature/prediction artifact references are relative to their manifest root. `.npz` files contain no Python pickles. A frozen label schema is saved with every checkpoint. Keep one feature contract per model comparison.
