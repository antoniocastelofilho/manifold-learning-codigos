# Dados

`digitos.npz` traz 1797 algarismos manuscritos, cada um com 8 × 8 pixels: a matriz `X` tem uma imagem por linha, com tons inteiros de 0 a 16, e o vetor `y` diz qual é o algarismo.

- **Autores:** E. Alpaydin e C. Kaynak.
- **Origem:** *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, 1998, https://doi.org/10.24432/C50P49.
- **Licença:** [Creative Commons Atribuição 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.pt-br).
- **O que mudou:** é a parte de testes do conjunto, o arquivo `optdigits.tes`, com os mesmos valores, gravada no formato da NumPy.

A licença MIT dos códigos não vale para os algarismos. Quem os redistribuir deve manter a atribuição acima.

Os arquivos `mapas_*.npz` foram calculados por nós, com o programa `Codigos/figuras/figuras_cap5.py`. Eles guardam os mapas em duas dimensões do rolo suíço, do toro, das imagens em rotação e dos algarismos, para que as figuras do Capítulo 5 possam ser refeitas sem scikit-learn e umap-learn.

O arquivo `janela.json` também foi calculado por nós, com a parte `janela` do programa `Codigos/figuras/figuras_cap8.py`. Ele guarda os erros e as contagens das reconstruções da Figura 8.3 e da Tabela 8.5. Falta nele, de propósito, o caso de ruído 0,08 com *h* = 0,1.
