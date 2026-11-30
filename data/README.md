# data/ (no versionado)

Los datos no se suben al repositorio. Estructura esperada en local y en Kaggle (dataset privado):

```
data/
├── raw/fc_resenas_202610261028.json      export original
├── interim/clean.parquet                 tras src/data/clean.py
├── interim/pseudo.parquet                tras src/data/pseudonimizar.py
└── processed/{train,val,test,corpus_split}.parquet   tras src/data/split.py
```
