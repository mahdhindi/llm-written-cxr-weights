# Simple features alone (no model)

| Set | Feature alone | AUROC [95% CI] | max(AUROC, 1-AUROC) | Direction |
|---|---|---|---|---|
| practice set (n=782) | original height (px) | 0.073 [0.055, 0.090] | 0.927 | higher on normal |
| practice set (n=782) | original width (px) | 0.110 [0.086, 0.132] | 0.890 | higher on normal |
| practice set (n=782) | aspect ratio (width / height) | 0.877 [0.851, 0.900] | 0.877 | higher on pneumonia |
| practice set (n=782) | padding fraction (black-bar share of the square) | 0.877 [0.851, 0.900] | 0.877 | higher on pneumonia |
| practice set (n=782) | mean brightness | 0.479 [0.438, 0.520] | 0.521 | higher on normal |
| practice set (n=782) | mean edge strength (Sobel magnitude) | 0.109 [0.087, 0.133] | 0.891 | higher on normal |
| test folder (n=618) | original height (px) | 0.079 [0.059, 0.101] | 0.921 | higher on normal |
| test folder (n=618) | original width (px) | 0.048 [0.034, 0.064] | 0.952 | higher on normal |
| test folder (n=618) | aspect ratio (width / height) | 0.703 [0.658, 0.744] | 0.703 | higher on pneumonia |
| test folder (n=618) | padding fraction (black-bar share of the square) | 0.703 [0.658, 0.744] | 0.703 | higher on pneumonia |
| test folder (n=618) | mean brightness | 0.427 [0.379, 0.472] | 0.573 | higher on normal |
| test folder (n=618) | mean edge strength (Sobel magnitude) | 0.154 [0.126, 0.187] | 0.846 | higher on normal |
