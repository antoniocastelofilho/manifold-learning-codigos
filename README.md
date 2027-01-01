# Manifold Learning: códigos do livro

Códigos em Python do livro *Manifold Learning*, de Antonio Castelo Filho. Estão aqui os códigos dos doze capítulos.

English version: the codes of the English edition are in the folder [english](english/README.md).

O livro imprime só os códigos curtos, que ajudam a explicar as ideias. Aqui estão todos: os impressos, os que ficaram fora do texto e os programas que geram as figuras e os números das tabelas.

## Como começar

É preciso ter Python 3 com NumPy, SciPy, Matplotlib e scikit-image. No Terminal, dentro desta pasta:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python exemplos/capitulo_01.py
```

No Windows, a segunda linha é `.venv\Scripts\activate`, e `python3` pode chamar-se `python` ou `py`.

Cada programa em `exemplos/` usa os códigos de um capítulo e mostra os resultados na tela, em poucos segundos. O do Capítulo 12, que junta todos os passos, pode levar até meio minuto.

## O que há em cada pasta

| Pasta | Conteúdo |
|---|---|
| `Codigos/python/` | as funções, cada uma em um arquivo com o seu nome |
| `Codigos/dados/` | os dados usados nos experimentos, com a origem e a licença |
| `Codigos/figuras/` | os programas que geram as figuras e os números das tabelas |
| `exemplos/` | um programa curto por capítulo, para ver os códigos funcionando |
| `Figuras/` | as figuras do livro, em PDF |
| `english/` | os mesmos códigos, exemplos e figuras, da edição em inglês |

## Onde está cada código

O número é o da listagem no livro. Os códigos sem número estão só aqui.

### Capítulo 1: O que os Dados Dizem?

| Código | Arquivo | O que faz |
|---|---|---|
| 1.1 | [`distancias`](Codigos/python/distancias.py) | Distâncias entre todos os pontos de uma amostra |
| 1.2 | [`resumo_distancias`](Codigos/python/resumo_distancias.py) | Variação relativa das distâncias e distância típica ao vizinho mais próximo |
| 1.3 | [`embaralha`](Codigos/python/embaralha.py) | Embaralhamento das variáveis, uma a uma |
| só aqui | [`imagens_rotacao`](Codigos/python/imagens_rotacao.py) | Imagens da letra L em rotação, sem o ruído |

### Capítulo 2: Um Espaço que Resume: a Redução Linear

| Código | Arquivo | O que faz |
|---|---|---|
| 2.1 | [`pca`](Codigos/python/pca.py) | Análise de componentes principais |
| 2.2 | [`mds`](Codigos/python/mds.py) | Escalonamento multidimensional clássico |
| só aqui | [`discriminante`](Codigos/python/discriminante.py) | Direções que melhor separam as classes |
| só aqui | [`rolo_suico`](Codigos/python/rolo_suico.py) | Amostra do rolo suíço, uniforme em relação à área |

### Capítulo 3: A Hipótese da Variedade

| Código | Arquivo | O que faz |
|---|---|---|
| 3.1 | [`dimensao_pca`](Codigos/python/dimensao_pca.py) | Dimensão pela PCA local |
| 3.2 | [`dimensao_distancias`](Codigos/python/dimensao_distancias.py) | Dimensão pelas distâncias aos vizinhos |

### Capítulo 4: Métodos Espectrais

| Código | Arquivo | O que faz |
|---|---|---|
| 4.1 | [`pca_nucleo`](Codigos/python/pca_nucleo.py) | PCA com núcleo |
| 4.2 | [`isomap`](Codigos/python/isomap.py) | Isomap; usa [`grafo`](Codigos/python/grafo.py) e [`pca_nucleo`](Codigos/python/pca_nucleo.py) |
| 4.3 | [`laplaciano`](Codigos/python/laplaciano.py) | Autovetores do laplaciano, com a correção da densidade |
| só aqui | [`grafo`](Codigos/python/grafo.py) | Grafo dos *K* vizinhos |
| só aqui | [`lle`](Codigos/python/lle.py) | Matriz do método LLE e os seus menores autovetores |
| só aqui | [`ltsa`](Codigos/python/ltsa.py) | Matriz do alinhamento de espaços tangentes (LTSA) |
| só aqui | [`pca_grafo`](Codigos/python/pca_grafo.py) | PCA com grafo e PCA topológica |

### Capítulo 5: Visualização e Avaliação

| Código | Arquivo | O que faz |
|---|---|---|
| 5.1 | [`afinidades`](Codigos/python/afinidades.py) | As probabilidades do t-SNE |
| 5.2 | [`tsne`](Codigos/python/tsne.py) | O t-SNE, pelo gradiente |
| 5.3 | [`confianca`](Codigos/python/confianca.py) | Confiabilidade e continuidade |

### Capítulo 6: Reconstrução de Curvas e Superfícies

| Código | Arquivo | O que faz |
|---|---|---|
| 6.1 | [`normais`](Codigos/python/normais.py) | Normais pela PCA local, orientadas ao longo de uma árvore |
| 6.2 | [`particao`](Codigos/python/particao.py) | Partição da unidade com polinômios locais |
| só aqui | [`adaptativa`](Codigos/python/adaptativa.py) | Árvore de cubos e testes de robustez; usa [`particao`](Codigos/python/particao.py) |
| só aqui | [`hermite`](Codigos/python/hermite.py) | Interpolação radial com dados de Hermite, em qualquer dimensão |
| só aqui | [`rbf_local`](Codigos/python/rbf_local.py) | Correções radiais da altura local; usa [`hermite`](Codigos/python/hermite.py) e [`particao`](Codigos/python/particao.py) |

### Capítulo 7: Reconstrução em Qualquer Codimensão

| Código | Arquivo | O que faz |
|---|---|---|
| 7.1 | [`local_k`](Codigos/python/local_k.py) | Função local com *k* componentes |
| 7.2 | [`alinha`](Codigos/python/alinha.py) | Alinhamento das bases normais, em largura |
| só aqui | [`codimensao`](Codigos/python/codimensao.py) | A reconstrução completa, com referenciais sincronizados ou sem referenciais; usa [`local_k`](Codigos/python/local_k.py) e [`particao`](Codigos/python/particao.py) |

### Capítulo 8: Da Equação ao Complexo

| Código | Arquivo | O que faz |
|---|---|---|
| 8.1 | [`continua`](Codigos/python/continua.py) | Continuação na triangulação de Kuhn |
| só aqui | [`malha`](Codigos/python/malha.py) | A mesma continuação em blocos, mais rápida, com as células de todas as dimensões, o recorte, as contagens e a projeção dos dados |

A versão daqui é didática. Uma implementação rápida da continuação, em C++, é o FCH, de L. M. Reia, em https://github.com/lucasmreia/fch.

### Capítulo 9: Topologia

| Código | Arquivo | O que faz |
|---|---|---|
| 9.1 | [`homologia`](Codigos/python/homologia.py) | Homologia módulo 2, números de Betti e complexo de Rips |
| só aqui | [`topologia`](Codigos/python/topologia.py) | Escolha de dados espalhados, homologia com coeficientes reais e laplaciano persistente |

### Capítulo 10: Análise na Variedade

| Código | Arquivo | O que faz |
|---|---|---|
| 10.1 | [`cotangentes`](Codigos/python/cotangentes.py) | As matrizes da energia e das áreas de uma malha |
| 10.2 | [`calor`](Codigos/python/calor.py) | Distâncias pelo método do calor; usa [`cotangentes`](Codigos/python/cotangentes.py) |
| só aqui | [`superficie`](Codigos/python/superficie.py) | Malha de triângulos a partir do complexo, valores nos dados e grafo das arestas; usa [`malha`](Codigos/python/malha.py) |

### Capítulo 11: Dimensão Alta

| Código | Arquivo | O que faz |
|---|---|---|
| 11.1 | [`lote`](Codigos/python/lote.py) | Todas as funções locais em uma só conta; usa [`local_k`](Codigos/python/local_k.py) e [`particao`](Codigos/python/particao.py) |
| 11.2 | [`corrige`](Codigos/python/corrige.py) | Correção dos vértices por Gauss-Newton |
| só aqui | [`paralelo`](Codigos/python/paralelo.py) | A reconstrução em blocos e em vários processos, e o alinhamento por níveis; usa [`lote`](Codigos/python/lote.py) e [`codimensao`](Codigos/python/codimensao.py) |
| só aqui | [`rede`](Codigos/python/rede.py) | Rede neural pequena, com o treino, só com NumPy |
| só aqui | [`cubos`](Codigos/python/cubos.py) | Contagem das células e números de Betti de uma hipersuperfície, pelos sinais de *F*; usa a biblioteca Numba |

### Capítulo 12: Aplicações

| Código | Arquivo | O que faz |
|---|---|---|
| 12.1 | [`roteiro`](Codigos/python/roteiro.py) | Da tabela ao complexo, com todos os passos do livro; usa [`codimensao`](Codigos/python/codimensao.py), [`paralelo`](Codigos/python/paralelo.py) e [`malha`](Codigos/python/malha.py) |
| 12.2 | [`atrasos`](Codigos/python/atrasos.py) | Vetores de atraso de uma série no tempo |
| só aqui | [`orientavel`](Codigos/python/orientavel.py) | Diz se uma superfície é orientável |

As listagens do livro omitem as primeiras linhas do arquivo, com os `import`. Os arquivos daqui estão completos.

## Usar um código no seu programa

Os arquivos de `Codigos/python/` só definem funções, e por isso não mostram nada quando executados sozinhos. Para usar um deles, abra o Python nessa pasta:

```python
import numpy as np
from distancias import distancias

X = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
print(distancias(X))
```

Para usá-los a partir de outra pasta, acrescente antes o caminho, como fazem os programas de `exemplos/`:

```python
import sys
sys.path.insert(0, "caminho/para/Codigos/python")
```

## Refazer as figuras e as tabelas

```
python Codigos/figuras/figuras_cap1.py
python Codigos/figuras/figuras_cap2.py
python Codigos/figuras/figuras_cap3.py
python Codigos/figuras/figuras_cap4.py
python Codigos/figuras/figuras_cap5.py figuras
python Codigos/figuras/figuras_cap6.py
python Codigos/figuras/figuras_cap7.py
python Codigos/figuras/figuras_cap8.py plano ordem figura_janela superficies exercicios
python Codigos/figuras/figuras_cap9.py ciclos malhas pentagono orientacao rips laplaciano
python Codigos/figuras/figuras_cap10.py
python Codigos/figuras/figuras_cap11.py custo pca lotes rede livre auto fch exercicios
python Codigos/figuras/figuras_cap12.py
```

| Programa | Figuras do livro | Tabelas do livro |
|---|---|---|
| [`figuras_cap1.py`](Codigos/figuras/figuras_cap1.py) | 1.1 a 1.6 | 1.1 e 1.3 |
| [`figuras_cap2.py`](Codigos/figuras/figuras_cap2.py) | 2.1 a 2.6 | 2.1, 2.2 e 2.3 |
| [`figuras_cap3.py`](Codigos/figuras/figuras_cap3.py) | 3.1 a 3.5 | 3.1 e 3.3 |
| [`figuras_cap4.py`](Codigos/figuras/figuras_cap4.py) | 4.1 a 4.6 | 4.2 e 4.3 |
| [`figuras_cap5.py`](Codigos/figuras/figuras_cap5.py) | 5.1 a 5.6 | 5.2 |
| [`figuras_cap6.py`](Codigos/figuras/figuras_cap6.py) | 6.1 a 6.7 | 6.1 a 6.4 |
| [`figuras_cap7.py`](Codigos/figuras/figuras_cap7.py) | 7.1 a 7.3 | 7.1 e 7.2 |
| [`figuras_cap8.py`](Codigos/figuras/figuras_cap8.py) | 8.1 a 8.3 | 8.1, 8.3 e 8.5 |
| [`figuras_cap9.py`](Codigos/figuras/figuras_cap9.py) | 9.1 a 9.4 | 9.1 |
| [`figuras_cap10.py`](Codigos/figuras/figuras_cap10.py) | 10.1 e 10.2 | 10.1 a 10.5 |
| [`figuras_cap11.py`](Codigos/figuras/figuras_cap11.py) | 11.1 a 11.4 | 11.1, 11.2, 11.3 e 11.5 |
| [`tempos_fch.py`](Codigos/figuras/tempos_fch.py) | | 11.4 |
| [`figuras_cap12.py`](Codigos/figuras/figuras_cap12.py) | 12.1 a 12.7 | 12.2 a 12.4 |
| [`figura_guia.py`](Codigos/figuras/figura_guia.py) | a do guia de leitura | |
| [`repeticoes.py`](Codigos/figuras/repeticoes.py) | | 4.4 e 8.4 |
| [`exercicios.py`](Codigos/figuras/exercicios.py) | | as das respostas dos exercícios |

Os programas gravam as figuras em `Figuras/`, por cima das que estão lá, e mostram na tela os números das tabelas, do texto e de alguns exercícios.

O programa do Capítulo 4 leva um ou dois minutos. Para rodar só uma parte, escreva o nome dela: `rolo`, `escala`, `aneis`, `densidade`, `algarismos` ou `imagens`. Por exemplo, `python Codigos/figuras/figuras_cap4.py aneis`.

O programa do Capítulo 5 também tem partes. Os mapas da Figura 5.6 já vêm calculados, em `Codigos/dados/mapas_*.npz`, e a parte `figuras` só os desenha. As partes `teoria` e `vazamento` também não pedem mais nada. As outras (`rolo`, `toro`, `imagens`, `algarismos`, `ruido`, `grupos` e `exercicios`) usam as bibliotecas scikit-learn e umap-learn. Para instalá-las, em outro ambiente de preferência, porque a umap-learn pode exigir uma versão mais antiga da NumPy:

```
pip install -r requirements-mapas.txt
```

As quatro primeiras recalculam os mapas e gravam por cima dos que estão lá. Outras versões das bibliotecas, ou outro computador, podem mudar um pouco os números do t-SNE e do UMAP.

O programa do Capítulo 6 tem as partes `pesos`, `orientacao`, `ordem`, `robustez`, `arvore`, `hermite`, `toro`, `superficie` e `exercicios`. A parte `toro` leva cerca de dois minutos, e as outras, menos de meio minuto cada uma.

O programa do Capítulo 7 tem as partes `curva`, `toro4`, `toro6`, `comparacao`, `mobius`, `pentagono` e `exercicios`, e leva cerca de dois minutos.

No Capítulo 8, a linha acima deixa de fora a parte `janela`, que faz as reconstruções da Tabela 8.5 e da Figura 8.3 e demora mais. Com cada ruído até 0,04, são cerca de um a dois minutos. Com 0,08, o último caso, de *h* = 0,1, é muito mais demorado, e nós o interrompemos. Os resultados dela já estão em `Codigos/dados/janela.json`, e a parte `figura_janela` os usa. Para refazer a conta de um só ruído, escreva-o depois do nome da parte: `python Codigos/figuras/figuras_cap8.py janela 0.02`.

No Capítulo 9, a linha acima deixa de fora as partes `diagramas` e `exercicios`, que usam o pacote ripser:

```
pip install -r requirements-topologia.txt
```

O programa do Capítulo 10 tem as partes `angulos`, `media`, `ordem`, `espectro`, `desenrola`, `regressao`, `desenhos` e `exercicios`. Quase todas levam meio minuto ou menos. A parte `ordem` é a mais demorada, por causa da malha mais fina, de lado 0,05. Para usar só uma das malhas, escreva o lado depois do nome da parte: `python Codigos/figuras/figuras_cap10.py ordem 0.1`.

No Capítulo 11, a linha acima deixa de fora a parte `s2s2`, da variedade de dimensão 4 em **R**³² e da Figura 11.4, que usa a biblioteca Numba. Ela pode exigir uma versão mais antiga da NumPy, e por isso convém instalá-la em outro ambiente:

```
pip install -r requirements-cubos.txt
python Codigos/figuras/figuras_cap11.py s2s2
```

A parte `rede` leva cerca de três minutos, e as outras, cerca de um minuto ou menos cada uma. Os tempos que o programa mostra dependem do computador. As partes `lotes`, `rede`, `livre` e `s2s2` repartem o trabalho entre quatro processos de um modo que o Windows não oferece. Nele, use o WSL (Linux dentro do Windows).

O programa `tempos_fch.py` está aqui como registro de como os tempos da Tabela 11.4 foram medidos. Ele precisa de uma interface em Python do FCH que não faz parte deste repositório nem do repositório público do FCH.

O programa do Capítulo 12 tem as partes `imagens`, `burgers`, `series`, `limites`, `pentagono`, `sintetico`, `exercicios`, `credito` e `passos`. A parte `pentagono` leva cerca de três a cinco minutos e guarda o complexo em `/tmp/pentagono_cap12.npz`, para não o refazer na próxima vez. No Windows, é preciso trocar esse caminho no programa. As outras levam menos de meio minuto cada uma, menos a `credito`, que leva cerca de dois.

A linha acima deixa de fora duas partes, que usam dados que não estão aqui. Os dois conjuntos são do repositório da UCI:

- A parte `credito`, da Figura 12.6, usa o [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), de I.-C. Yeh. Baixe o arquivo e descompacte-o.
- A parte `passos`, da Figura 12.5 e da Tabela 12.4, usa o [Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities), de B. Barshan e K. Altun. Baixe o arquivo, de cerca de 170 MB, e não o descompacte.

Escreva o caminho do arquivo depois do nome da parte, entre aspas se ele tiver espaços:

```
pip install -r requirements-credito.txt
python Codigos/figuras/figuras_cap12.py credito "default of credit card clients.xls"
python Codigos/figuras/figuras_cap12.py passos "daily+and+sports+activities.zip"
```

O programa `repeticoes.py` repete em dez sorteios experimentos dos Capítulos 4, 7 e 8. Tem as partes `janela`, `metades`, `imagens` e `toros`, usa quatro processos e leva cerca de vinte minutos, quase todos na parte `janela`. Para rodar só uma parte, escreva o nome dela, como em `python Codigos/figuras/repeticoes.py metades`.

O programa `exercicios.py` faz as contas de exercícios de computação resolvidos no livro. Escreva o número do exercício, como em `python Codigos/figuras/exercicios.py 8.13`. Cada um leva menos de um minuto e meio. O 5.16 usa as bibliotecas de `requirements-mapas.txt`, e o 11.14, a de `requirements-cubos.txt`.

Os dados embaralhados e os pontos ao acaso dependem do sorteio. Por isso, nas linhas dos embaralhados, `exemplos/capitulo_01.py` pode diferir da Tabela 1.3 no último algarismo.

Testado com Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1, Matplotlib 3.11.2, scikit-image 0.26.0, ripser 0.7.1 e xlrd 2.0.2. Os mapas do Capítulo 5, com scikit-learn 1.10.0, umap-learn 0.6.1 e NumPy 2.5.5. A parte `s2s2` do Capítulo 11, com Numba 0.68.1 e NumPy 2.5.5.

## Trabalhos relacionados

- Continuação por cubos, o FCH (Capítulos 8 e 11): L. M. Reia, M. Gameiro, T. B. M. Ribeiro e A. Castelo, *A Fast High-Dimensional Continuation Hypercubes Algorithm*, Computers & Graphics 129, 104237, 2025, https://doi.org/10.1016/j.cag.2025.104237.
- Dados sintéticos da parte `sintetico` (Capítulo 12): gerador da dissertação de mestrado de M. L. Ribeiro Junior (ICMC, USP, em preparação, 2026), sem os dados faltantes.

## Licença

Os códigos têm a licença MIT, no arquivo [LICENSE](LICENSE): podem ser usados, modificados e distribuídos, desde que se mantenha o aviso de autoria. A licença não se estende ao texto do livro, às figuras em `Figuras/` nem aos dados.

Os algarismos manuscritos em `Codigos/dados/digitos.npz` são de E. Alpaydin e C. Kaynak (UCI Machine Learning Repository, https://doi.org/10.24432/C50P49) e têm a licença CC BY 4.0. Os detalhes estão em [`Codigos/dados`](Codigos/dados/README.md).

Duas partes do programa do Capítulo 12 pedem conjuntos de dados que não são distribuídos aqui, ambos do UCI Machine Learning Repository, com a licença CC BY 4.0: *Default of Credit Card Clients*, de I.-C. Yeh (https://doi.org/10.24432/C55S3H), e *Daily and Sports Activities*, de B. Barshan e K. Altun (https://doi.org/10.24432/C5C59F).
