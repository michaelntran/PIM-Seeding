| read set | minimizers looked up | positions returned | positions / minimizer | bytes back / read | bytes back / base read | CPU time offloaded (32 thr) | MB back / ms CPU saved | break-even BW, raw 8 B | break-even BW, split-packed | break-even BW, varint |
|---|---|---|---|---|---|---|---|---|---|---|
| Short reads · simulated | 8.4 M | 230 M | 27.3 | 4.7 KB | 31 B | 65 ms | 28.7 | 38 GB/s | 58 GB/s | never |
| Short reads · real HG002 | 8.7 M | 374 M | 43.1 | 7.6 KB | 51 B | 74 ms | 40.7 | 92 GB/s | never | never |
| HiFi-like · simulated | 14.6 M | 42 M | 2.8 | 37.9 KB | 3 B | 121 ms | 3.2 | 4 GB/s | 3 GB/s | 3 GB/s |
| HiFi-like · real HG002 | 15.0 M | 67 M | 4.5 | 73.5 KB | 4 B | 165 ms | 3.6 | 4 GB/s | 4 GB/s | 7 GB/s |
| ONT · simulated | 21.9 M | 534 M | 24.4 | 350.4 KB | 35 B | 423 ms | 10.3 | 11 GB/s | 8 GB/s | 8 GB/s |
| ONT · real HG002 | 28.1 M | 606 M | 21.6 | 203.5 KB | 33 B | 568 ms | 8.7 | 9 GB/s | 7 GB/s | 8 GB/s |
