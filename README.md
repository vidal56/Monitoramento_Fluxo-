# Monitoramento de fluxo de pessoas na porta

Trabalho final da disciplina de **Visão Computacional** — Ciência da Computação, UFG.

| | |
|---|---|
| **Integrantes** | Luann David Gomes de Souza · Gabriel Santiago Vidal Cardoso · João Victor Gonçalves de Moura |
| **Repositório** | <https://github.com/vidal56/Monitoramento_Fluxo-> |
| **Vídeo de apresentação** | <https://drive.google.com/drive/folders/1NXfmzuOAvNiCo0wzo-DpIDMilYLXXiHa?usp=drive_link> |
| **Documento técnico** | [`docs/pipeline_explicada.pdf`](docs/pipeline_explicada.pdf) (pipeline completo, com figuras) |

---

## 1. Objetivo

Uma câmera fixa na porta de um prédio estima **quantas pessoas entram**, **quantas saem** e
**quantas estão lá dentro** (ocupação = entradas − saídas). Para cada entrada, o sistema também diz
**para que lado a pessoa foi** depois de cruzar a porta (esquerda, em frente ou direita).

O sistema foi pensado para rodar depois num **hardware embarcado** preso à porta, sem GPU. Por isso o
núcleo usa técnicas clássicas, leves e explicáveis, e cada etapa mede o próprio tempo de processamento.

## 2. Técnicas de Visão Computacional utilizadas

| Técnica (tópico do enunciado) | Onde | Para que serve no projeto |
|---|---|---|
| **Detecção / segmentação de foreground**: background subtraction com **MOG2** + morphology (opening, closing) + `findContours` | `src/detector.py` | separar as pessoas do fundo e gerar as bounding boxes |
| **Tracking**: **Kalman filter** (velocidade constante) + **Hungarian algorithm** | `src/tracker.py` | manter um ID por pessoa ao longo dos quadros e prever a posição durante oclusões |
| **Optical flow**: **Lucas-Kanade** piramidal esparso, com pontos **Shi-Tomasi** só sobre o foreground | `src/flow.py` | medir o vetor de movimento de cada pessoa: sentido do cruzamento e lado para onde foi |
| **Geometria**: linha virtual com zona morta (deadband) | `src/counter.py` | transformar trajetórias em eventos de ENTRADA e SAÍDA |
| **ROI + redução de resolução** | `src/roi.py` | processar só a região da porta, que é o maior ganho de velocidade |

**Deep Learning como complemento** (o enunciado permite o uso complementar): o detector **YOLO26n**
(Ultralytics) pode substituir o MOG2, e o **ByteTrack** pode substituir o nosso tracker. O ByteTrack
também usa Kalman filter e Hungarian algorithm por dentro. Mesmo nesse modo, o optical flow, a máscara
do MOG2 e a contagem continuam sendo as etapas clássicas acima. Os dois modos são comparados na seção 7.

## 3. Pipeline

```text
frame ──► ROI + resize ──► detector ──────────────► tracker ──────────────► optical flow ──► linha virtual
          (só a porta)     MOG2 + morphology         Kalman + Hungarian       Lucas-Kanade      ENTRADA / SAÍDA
                           ou YOLO (complemento)     ou ByteTrack (complemento)                 ocupação, lado
```

| Etapa | Arquivo | O que recebe → o que entrega |
|---|---|---|
| ROI | `src/roi.py` | quadro inteiro → recorte da porta, reduzido por `scale` |
| Detecção | `src/detector.py` | recorte → bounding boxes; no MOG2, estima também quantas pessoas há num blob de pessoas coladas |
| Tracking | `src/tracker.py` | caixas → tracks com ID persistente e trajetória |
| Optical flow | `src/flow.py` | tracks + máscara de foreground → vetor de movimento por pessoa (mediana dos pontos) |
| Contagem | `src/counter.py` | tracks + flow → eventos, contadores, ocupação e lado |
| Pipeline | `src/pipeline.py` | junta as etapas; usado tanto pela linha de comando quanto pela interface |
| Aplicação | `src/main.py`, `src/interface.py` | linha de comando e interface gráfica (Tkinter) |

**Principais decisões de projeto**

- **Optical flow esparso, não dense:** o custo cresce com o número de pessoas, não com o tamanho da
  imagem. Os pontos são escolhidos só sobre o foreground (a pessoa), porque o fundo parado teria
  flow ≈ 0, e o vetor final é a **mediana** dos pontos, que é robusta a outliers.
- **O optical flow decide entrada ou saída** (`line.direction_source: flow`). O cruzamento da linha
  dispara o evento, e o sentido vem da projeção do flow na normal da linha. Como o flow é medido nos
  pixels da própria pessoa, ele não depende de o tracker ter mantido o ID certo. Sem flow suficiente,
  o sentido vem da geometria. Cada evento registra se flow e geometria concordam (`flow_confirma`).
- **Deadband** em torno da linha evita contar a tremida do centroide, e cada track conta no máximo
  uma vez por sentido.
- **Tracks ainda não confirmados também observam a linha:** se o cruzamento acontece logo depois de
  uma oclusão, ele fica pendente e é emitido quando o track for confirmado.
- **Para onde a pessoa foi:** depois do cruzamento, os vetores de flow viram vetores unitários e são
  acumulados até a pessoa sumir. A direção média, comparada com a frente de quem anda, dá esquerda,
  em frente ou direita (com limiar de 20°).
- **Módulos desacoplados** e **todos os parâmetros em YAML**: cada etapa pode ser medida e trocada sem
  mexer nas outras.

## 4. Bibliotecas e ferramentas

| Biblioteca | Uso |
|---|---|
| Python 3.12 | linguagem |
| OpenCV (`opencv-python`) | MOG2, morphology, contours, Lucas-Kanade, Shi-Tomasi, leitura e escrita de vídeo, desenho |
| NumPy | álgebra do Kalman filter e geometria da linha |
| SciPy | Hungarian algorithm (`linear_sum_assignment`); opcional, há um matching guloso de reserva |
| PyYAML | configuração |
| Tkinter | interface gráfica |
| Ultralytics + lap | YOLO26n e ByteTrack (complemento de Deep Learning) |

## 5. Instalação

```bash
git clone https://github.com/vidal56/Monitoramento_Fluxo-.git
cd Monitoramento_Fluxo-
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# PyTorch só para CPU (bem menor que a versão com CUDA; o projeto não precisa de GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

O peso do modelo `modelos/yolo26n.pt` é baixado sozinho na primeira execução com YOLO. Em Linux, a
interface precisa do Tkinter (`sudo apt install python3-tk`, se não vier com o Python). Sem tela
(servidor, embarcado), use `opencv-python-headless`.

### Vídeos de teste

Os vídeos ficam em `dados/` e **não estão no repositório**, por tamanho e por privacidade.

| Vídeo | Onde obter | Config pronta |
|---|---|---|
| `people-detection.mp4` | [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4) (CC BY 4.0) | `config_people_detection.yaml` |
| `TwoEnterShop1front.mp4` | [dataset CAVIAR](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/), convertido de MPEG para MP4 | `config_TwoEnterShop1front.yaml` |
| `teste1.mp4` | gravado pelo grupo na porta de vidro; não é publicado (privacidade) | `config_teste1.yaml` |
| `sintetico.avi` | gerado por `src/gerar_video_sintetico.py` (o teste cria sozinho) | — |

```bash
curl -L -o dados/people-detection.mp4 \
  https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4
```

## 6. Como executar

### Interface gráfica (recomendado)

```bash
python src/interface.py                                   # abre dados/people-detection.mp4, se existir
python src/interface.py --video dados/meu_video.mp4
python src/interface.py --video 0                         # webcam
```

1. **Abrir vídeo…** (ou **Webcam**). Se existir um `config_<nome_do_video>.yaml`, a linha e os
   parâmetros são carregados sozinhos.
2. Escolha um quadro no controle deslizante e **arraste sobre o vídeo** para desenhar a linha que a
   pessoa precisa atravessar (atalho `L`). Opcional: **Desenhar ROI** (`R`) em volta da porta.
3. A seta **verde** é o sentido de ENTRADA. **Inverter entrada** (`I`) troca o sentido.
4. Em **"Quem encontra e acompanha as pessoas"**, escolha `mog2` + `kalman` (clássico) ou
   `yolo` + `bytetrack` (Deep Learning).
5. **Iniciar** (`Espaço` pausa, `Esc` para). Nos primeiros segundos o fundo é aprendido e nada é
   contado. **Mostrar máscara do MOG2** pinta de magenta o foreground.
6. **Salvar config…** grava um YAML que também roda pela linha de comando. Os resultados vão para
   `resultados/<video>_gui_eventos.csv`, `_resumo.json` e `_saida.mp4`.

**Overlay:** caixa cinza = detecção; caixa verde = track com ID (laranja = sem detecção neste quadro,
posição prevista pelo Kalman); ponto amarelo = ponto que cruza a linha; linha azul-clara =
trajetória; seta magenta = optical flow. A linha pisca em amarelo a cada contagem.

### Linha de comando

```bash
# teste de regressão com ground truth exato: deve terminar com "RESULTADO: PASSOU"
python tests/test_sintetico.py

# vídeo de exemplo (padrão das configs: YOLO + ByteTrack)
python src/main.py --config config_people_detection.yaml --display     # q encerra

# mesmo vídeo com o pipeline 100% clássico
python src/main.py --config config_people_detection.yaml --detector mog2 --tracker kalman

# só medir velocidade, sem gravar vídeo
python src/main.py --config config_people_detection.yaml --no-video-out
```

`config.yaml` é a configuração da webcam (`source: 0`). Para um vídeo novo, calibre a linha na
interface e use **Salvar config…**, ou rode `python src/calibrar.py --video dados/seu_video.mp4`.

**Saídas** em `resultados/`: `*_eventos.csv` (um evento por cruzamento: quadro, tempo, ID, sentido,
nº de pessoas, flow, lado), `*_resumo.json` (contagens, FPS e milissegundos por etapa) e
`*_saida.mp4` (vídeo com overlay; fora do git).

## 7. Resultados

Contagens de **entradas / saídas**, comparadas com a contagem manual (ground truth):

| Vídeo | Ground truth | MOG2 + Kalman | YOLO + Kalman | YOLO + ByteTrack |
|---|---|---|---|---|
| Sintético (11 cruzamentos, 2 pares, pessoas se cruzando) | 7 / 6 | **7 / 6** | — | — |
| `people-detection.mp4` | 7 / 0 (4 esq., 3 dir.) | **7 / 0** (4 / 3) | **7 / 0** (4 / 3)¹ | **7 / 0** (4 / 3) |
| `teste1.mp4` (porta de vidro) | 1 / 1 | 1 / 2 | **1 / 1** | **1 / 1** |

¹ Numa versão anterior do Ultralytics, o YOLO + Kalman contou 8 entradas: uma troca de ID no trio de
pessoas coladas. O ByteTrack manteve os IDs. O YOLO não se aplica ao vídeo sintético, que tem formas
geométricas, não pessoas.

**Velocidade** no `people-detection.mp4`, só processamento, em CPU de notebook (Dell G15):
**~370 FPS** com MOG2 + Kalman (1,4 ms por quadro no detector) contra **~30 FPS** com YOLO
(31,6 ms por quadro no detector).

**Ganho da ROI** (vídeo `vtest.avi` do OpenCV, 768×576, versão inicial do pipeline, PC com 2 vCPU):

| Configuração | FPS |
|---|---:|
| Quadro inteiro, resolução cheia | 26,6 |
| ROI, resolução cheia | 53,8 |
| **ROI, scale 0,5 (padrão)** | **127,0** |
| ROI, scale 0,35 | 211,1 (as contagens já mudam) |

**Análise**

- No vídeo sintético, que tem ground truth exato, o pipeline clássico acertou as 13 pessoas dos 11
  cruzamentos, inclusive os pares lado a lado e as pessoas se cruzando. O flow concordou com a
  geometria em 11 de 11 eventos.
- No `teste1`, o MOG2 quebrou o corpo de uma pessoa em duas caixas (camisa da cor da parede) e contou
  uma saída a mais. O YOLO não depende do contraste com o fundo e acertou.
- YOLO + ByteTrack acertou todos os vídeos reais, mas é **mais de 10 vezes mais lento** em CPU. Para o
  embarcado sem GPU, o pipeline clássico é o que cabe; o YOLO serve de referência de qualidade.
- **Concordância com o optical flow mede consistência, não acurácia.** Por isso toda afirmação de
  acerto acima é feita contra contagem manual. Os vídeos reais ainda são curtos (de segundos a
  1 minuto).

## 8. Limitações

- **Background subtraction:** câmera tremendo, exposição automática, sombras fortes e reflexos em porta
  de vidro geram falsos positivos; uma pessoa parada por muito tempo vira fundo.
- **Oclusão:** quando duas pessoas se cruzam, o MOG2 funde as duas num blob e os IDs podem trocar.
- **Estimativa de grupos é heurística:** mede a largura do blob, não conta cabeças. Pessoas em fila
  indiana não aumentam a largura.
- **Ocupação acumula erro:** é entradas − saídas; em produção seria preciso zerar periodicamente
  (por exemplo, de madrugada).
- **Velocidade do YOLO:** ~30 FPS em CPU de PC; num Raspberry Pi seria bem menos sem acelerador.
- **Licença:** o Ultralytics (YOLO e ByteTrack) é AGPL-3.0, o que importa se o sistema virar produto.

## 9. Próximos passos

1. Gravar a porta real do instituto com a câmera fixa (com autorização) e contar manualmente alguns
   minutos para medir o erro em porcentagem.
2. Medir FPS no hardware embarcado escolhido (o `resumo.json` já traz o tempo de cada etapa).
3. Re-identificação por aparência (histograma de cor) depois de uma oclusão.
4. Várias câmeras enviando só os eventos para uma agregação central.

## 10. Estrutura do repositório

```text
├── README.md
├── requirements.txt
├── config.yaml                      # webcam
├── config_people_detection.yaml     # vídeo de exemplo da Intel
├── config_teste1.yaml               # vídeo do grupo (porta de vidro)
├── config_TwoEnterShop1front.yaml   # vídeo do CAVIAR
├── src/
│   ├── main.py                      # aplicação de linha de comando
│   ├── interface.py                 # interface gráfica (Tkinter)
│   ├── pipeline.py                  # junta as etapas, overlay e saídas
│   ├── roi.py  detector.py  tracker.py  flow.py  counter.py
│   ├── calibrar.py                  # escolher ROI e linha com o mouse (OpenCV)
│   └── gerar_video_sintetico.py     # vídeo com ground truth exato
├── tests/test_sintetico.py          # teste de regressão da contagem
├── docs/pipeline_explicada.pdf      # documento técnico com figuras
├── dados/                           # vídeos (fora do git)
├── modelos/                         # pesos do YOLO (baixados sozinhos, fora do git)
├── resultados/                      # eventos.csv e resumo.json de cada execução
└── apresentacao/                    # link do vídeo de apresentação
```

## 11. Créditos

- `people-detection.mp4`: Intel IoT DevKit sample-videos, licença CC BY 4.0.
- `TwoEnterShop1front`: EC Funded CAVIAR project / IST 2001 37540.
- `vtest.avi`: samples do OpenCV.
- YOLO e ByteTrack: Ultralytics (AGPL-3.0); ByteTrack: Zhang et al., ECCV 2022.

> **Privacidade:** vídeos de pessoas reais não são publicados neste repositório (o `.gitignore`
> bloqueia `dados/*.mp4` e as saídas em vídeo).
