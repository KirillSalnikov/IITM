# Сборка руководства IITM

Откройте готовое руководство [manual.pdf](manual.pdf). Исходный документ — [manual.tex](manual.tex). Из архива исходников начните в каталоге `docs/manual`.

Для сборки нужны XeLaTeX, пакеты TeX Live с русским языком, AMS, PGF/TikZ, fontspec, hyperref, mathtools, ragged2e, fancyhdr, enumitem, booktabs, tabularx и шрифты Liberation Serif, DejaVu Sans и DejaVu Sans Mono. Векторные иллюстрации для сборки уже находятся в `figures/`.

~~~sh
cd docs/manual
xelatex -halt-on-error manual.tex
xelatex -halt-on-error manual.tex
~~~

Для регенерации рисунков запустите в этом же каталоге `python3 figures.py`. Нужны NumPy, SciPy и Matplotlib. Скрипт читает локальные данные и CSV из `../../examples/sciice-ka80/`. Эти файлы входят в архив с исходниками. [Происхождение данных](data/README.md).

При установленном и собранном репозитории IITM скрипт `python3 trace_layers.py` заново рассчитывает один учебный CPU-блок, записывает `data/layers.csv` и сверяет последний слой с непрерывным расчётом. Разделы про автоматический интерфейс относятся к коммиту `5fbde61`. Исторические численные примеры и ссылки на исходную математическую реализацию зафиксированы для `1c92261`.
