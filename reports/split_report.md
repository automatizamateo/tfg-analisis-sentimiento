# Informe de distribución del split (Fase 0)

Semilla 42. Split por farmacia (`place_id`): ninguna farmacia aparece en dos conjuntos. Se retiraron 69 reseñas de train por ser casi-duplicados (misma clave normalizada) de reseñas de val/test.

## Tamaño

| split | reseñas | % | farmacias | ABSA (>=4 palabras) |
|---|---|---|---|---|
| train | 6609 | 70.1 | 209 | 6136 |
| val | 941 | 10.0 | 34 | 864 |
| test | 1872 | 19.9 | 62 | 1734 |

## Estrellas (nº y % dentro del split)

| split | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| train | 1047 (15.8%) | 108 (1.6%) | 163 (2.5%) | 456 (6.9%) | 4835 (73.2%) |
| val | 148 (15.7%) | 16 (1.7%) | 24 (2.6%) | 65 (6.9%) | 688 (73.1%) |
| test | 293 (15.7%) | 31 (1.7%) | 46 (2.5%) | 131 (7.0%) | 1371 (73.2%) |

## Idioma (% dentro del split)

| split | es | en | de | it | fr | resto |
|---|---|---|---|---|---|---|
| train | 81.4% | 8.0% | 3.4% | 1.9% | 1.1% | 4.1% |
| val | 80.8% | 9.4% | 2.6% | 3.1% | 1.1% | 3.2% |
| test | 81.4% | 8.3% | 2.7% | 1.7% | 1.8% | 4.2% |