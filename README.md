# scouting-app

App de Streamlit con los datos de FotMob de Ekstraklasa, la 1. liga checa y la 1. liga eslovaca, más las big five para los perfiles similares. Lee los CSV `*_latest.csv` de tus repos, así que se actualiza sola cuando corre GitHub Actions. La app guarda los datos en caché 6 h.

## Pestañas
- **Informe:** el informe de jugador estilo Urbanski. Incluye Z-Rating por pilares, percentiles p90, el top 10 del ranking de la liga y los perfiles similares (big five, tus ligas o todas). Los colores salen del escudo del club o los eliges a mano.
- **Rol y cuadrante:** un ranking oscuro "Complete wingers / strikers / …" con índice 0–100 y el cuadrante de los dos ejes del rol.
- **Tabla:** todo el grupo con Z-Rating, pilares y las métricas que elijas, con descarga en CSV.

Las posiciones disponibles son mediocentros y mediapuntas, extremos, delanteros, pivotes, laterales, centrales y porteros.

## Archivos
`app.py` (interfaz) · `data.py` (carga, posiciones, Z-Rating, similitud, roles) · `charts.py` (gráficos) · `fonts/` (Bebas Neue, licencia OFL)

## Z-Rating
Para cada métrica se calcula el z-score frente a los jugadores de la misma liga y posición, con el mínimo de minutos. Cada pilar vale 50 + 10 × la media de sus z, y el Z-Rating es la media ponderada de los pilares. En mediocentros y mediapuntas todos los pilares pesan igual; en el resto los pesos dependen de la posición (`WEIGHTS` en `data.py`).

## Posiciones (checa y big five)
`fotmob-czech-1liga` y `fotmob-top5` no guardan la posición de los jugadores. Para añadirla, copia en esos dos repos:
- `fotmob_positions.py` en la raíz
- `positions.yml` en `.github/workflows/`

Después ejecútalo una vez desde la pestaña Actions → «FotMob posiciones» → *Run workflow*. A partir de ahí corre solo cada lunes. Mientras no exista `data/positions.csv`, la app estima la posición de cada jugador a partir de sus estadísticas.

## CSV propio (ligas sin FotMob)
En la barra lateral, **Fuente de datos → CSV propio**. Sube uno o varios CSV con una fila por jugador
(p. ej. export de Wyscout). Columnas mínimas: `Player` y `Position`; recomendadas: `Team`, `League`, `Age`.
Las métricas pueden venir en percentiles 0–1 o en bruto (se pasan a percentil por posición).
Mismas pestañas: Informe, Ficha, Rol y cuadrante, Tabla. Todo se compara en percentiles (no hay minutos ni p90);
"Score" = media de percentiles por pilar, ponderada por posición. Código en `wy.py` y `csvmode.py`.
