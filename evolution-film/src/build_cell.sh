# cell_c.ispc = cell.ispc with a separate surface radius per cell (used from the first division on, see cells_c.py)
cd "$(dirname "$0")" && for n in cell cell_c; do mamba/envs/tools/bin/ispc $n.ispc -O3 --opt=fast-math --target=avx512spr-x16 --pic -o $n.o -h ${n}_ispc.h 2>&1 | grep -A6 -E "Error" | head -60; g++ -shared -o lib$n.so $n.o; done; cp libcell.so libcell_final.so
