# Monitoramento de fluxo de pessoas na porta

Trabalho final da disciplina de Visão Computacional — UFG.
Uma câmera fixa na porta do instituto estima **quantas pessoas entram e saem** e
**quantas estão no prédio**. Por padrão, as pessoas são detectadas com **YOLO** e rastreadas com
**ByteTrack**; o sentido e o lado vêm de optical flow clássico (Lucas-Kanade). Um pipeline 100%
clássico (MOG2 + Kalman), ~20× mais rápido, continua disponível para comparação e para
**hardware embarcado** sem GPU.

> Integrantes: _(preencher)_  ·  Repositório: _(link do GitHub)_  ·  Vídeo: _(link)_

---

## 1. Ideia e pipeline

```text
frame ──► ROI + resize ──► YOLO (person)        ──► ByteTrack            ──► Lucas-Kanade ──► linha virtual
          (só a porta)      (onde há pessoas?)     (quem é quem? ID)        (para onde vai?)   (entrada / saída)
                            alternativa clássica:  MOG2 + morphology  ──►  Kalman + Hungarian
```

| Etapa | Arquivo | Técnica | O que entrega |
|---|---|---|---|
| ROI | `src/roi.py` | recorte + redução (`scale`) | processa só a porta, em resolução menor |
| Detecção | `src/detector.py` | **YOLO26n** (classe `person`, padrão) ou MOG2 + morphology + `findContours` (clássico) | bounding boxes das pessoas |
| Estimativa de grupos | `src/detector.py` | só no MOG2: largura do blob vs largura esperada (perspectiva) | nº de pessoas em blobs de pessoas coladas |
| Tracking | `src/tracker.py` | **ByteTrack** (padrão, exige YOLO) ou Kalman filter + Hungarian algorithm | ID persistente e trajetória |
| Direção | `src/flow.py` | Lucas-Kanade piramidal em pontos Shi-Tomasi sobre o foreground | vetor de movimento por pessoa |
| Contagem | `src/counter.py` | linha virtual com deadband; **sentido decidido pelo optical flow** | entradas, saídas, ocupação |
| Para onde foi | `src/counter.py` | direção média do optical flow (vetores unitários) até a pessoa sumir | esquerda / em frente / direita |
| Pipeline | `src/pipeline.py` | junta as etapas acima (usado pela CLI e pela interface) | eventos e tempos por etapa |
| Interface | `src/interface.py` | Tkinter: desenhar a linha com o mouse e ver a contagem ao vivo | — |

**Decisões de projeto**

- **Optical flow esparso (Lucas-Kanade), não dense.** O custo cresce com o nº de pessoas, não com o
  tamanho da imagem. Os pontos são escolhidos só onde há foreground (sobre a pessoa), porque o fundo
  parado teria flow ≈ 0. O vetor final é a **mediana** dos pontos (robusta a outliers).
- **O optical flow decide entrada ou saída** (`line.direction_source: flow`, o padrão). O cruzamento
  da linha pelo centroide do track dispara o evento; o sentido vem do sinal da projeção do flow
  (mediana dos pontos sobre a pessoa) na normal da linha. Como o flow é medido nos pixels da própria
  pessoa, ele não depende de o tracker ter mantido o ID certo. Sem flow suficiente (`min_flow`), o
  sentido cai para a geometria. Com `direction_source: geometry` volta o comportamento antigo (lado
  de origem/destino decide e o flow só confirma). Cada evento no `eventos.csv` traz `fonte`
  (`flow` / `geometria`), `flow_normal` (px/quadro) e `flow_confirma` (flow e geometria concordam?
  `True` / `False` / vazio = sem flow suficiente).
- **Para onde a pessoa foi (esquerda / direita / em frente).** O eixo esquerda-direita é o *de quem
  está andando* (quem se afasta da câmera tem a esquerda igual à da imagem). Se o track some num
  quadro (oclusão, blob fragmentado), usa o flow do track detectado mais próximo (raio = tamanho da
  pessoa). Dois métodos em `line.lateral_method`:
  - `direcao` (padrão): só a **direção** do flow conta, não a intensidade. Após o cruzamento, cada
    vetor vira unitário (`v/|v|`; vetores menores que `min_flow` são ignorados) e os unitários são
    acumulados **até a pessoa sumir** (o tracker descartar o track). Se antes disso ela **voltar** em
    direção à linha (perder mais de 25% da maior distância que teve dela, `lateral_back_frac`), vale a
    média do momento em que esteve mais longe, sem o trecho de volta. A direção média é comparada com
    a frente de quem anda: ângulo > `lateral_min_deg` (20°) → direita, < −20° → esquerda, senão em
    frente. No `people-detection.mp4` todos os eventos saíram com o lado certo.
  - `soma`: soma da componente lateral do flow, em px, da aproximação até `lateral_window_s`
    segundos depois; passou de `lateral_min_px` → esquerda/direita.

  Colunas no CSV: `lado`, `angulo_lateral_graus` (direcao), `deslocamento_lateral_px` (soma),
  `lado_fonte` e `n_vetores_lado`.
- **Ponto que cruza a linha** (`line.anchor`): `center` (padrão, centro da caixa) ou `feet` (pés, base
  da caixa). Use `feet` quando a linha estiver no chão perto da câmera e quem sai for cortado pela borda
  de baixo da imagem (caso do `teste1.mp4`: com `center` a saída não era contada).
- **Cada track conta no máximo uma vez por sentido**, com **deadband** (zona morta em torno da linha)
  para não contar a tremida do centroide.
- **Tracks não confirmados também observam a linha.** Se uma pessoa reaparece perto da linha depois
  de uma oclusão, o cruzamento fica pendente e é emitido quando o track for confirmado.
- **Ocupação = entradas − saídas**, nunca negativa. Erros de contagem se acumulam: em produção seria
  preciso resetar (ex.: de madrugada) ou calibrar com uma contagem manual.

## 2. Como rodar

### Interface (recomendado para calibrar e demonstrar)

```bash
python src/interface.py                                  # abre e escolhe o vídeo
python src/interface.py --video dados/people-detection.mp4
python src/interface.py --video 0                        # webcam
```

1. **Abrir vídeo…** (ou **Webcam**). Se existir `config_<nome_do_video>.yaml`, a linha e os
   parâmetros são carregados sozinhos.
2. Escolha no controle deslizante um quadro bom e **arraste sobre o vídeo** para desenhar a linha
   que a pessoa precisa atravessar (atalho `L`). Opcional: **Desenhar ROI** (`R`) em volta da porta.
3. A seta **verde** é o sentido de ENTRADA; **Inverter entrada** (`I`) troca.
4. **Iniciar** (`Espaço` pausa). A contagem começa depois de aprender o fundo. Cada cruzamento entra
   na lista de eventos com o `Flow⊥` (componente do optical flow na normal da linha) e quem decidiu;
   quando a pessoa sai de cena (método `direcao`; ou ~2 s depois, no método `soma`), a coluna
   **Foi para** mostra se ela virou à esquerda, à direita ou seguiu em frente, e o painel "Para onde foi quem ENTROU" soma as pessoas por lado.
5. **Salvar config…** grava um YAML que também roda pela linha de comando (`src/main.py --config`).
   Os resultados vão para `resultados/<video>_gui_eventos.csv`, `_resumo.json` e `_saida.mp4`.

### Linha de comando

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) teste com ground truth exato (vídeo sintético) — deve imprimir PASSOU
python tests/test_sintetico.py

# 2) demonstração no vídeo de exemplo do OpenCV (dados/vtest.avi)
python src/main.py --config config.yaml --display      # q para sair; sem --display só grava o vídeo
```

Saídas em `resultados/`: `video_saida.mp4` (overlay), `eventos.csv` (cada cruzamento) e
`resumo.json` (contagens, FPS e milissegundos por etapa).

`dados/vtest.avi` vem dos samples do OpenCV
(<https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi>) e está no `.gitignore`.

### Usando o vídeo da porta do instituto

```bash
python src/calibrar.py --video dados/porta.mp4      # escolhe ROI e linha com o mouse, imprime o YAML
python src/main.py --video dados/porta.mp4 --display
```

1. Cole o `roi:` e o `line:` impressos no `config.yaml`.
2. Veja a seta verde **ENTRADA** no vídeo. Se estiver ao contrário, troque `line.in_direction`.
3. **Câmera vertical sobre a porta?** Use `detector.group_method: area` (a distância câmera-pessoa é
   quase constante). Câmera inclinada: mantenha `aspect`.
4. `tracker.max_age` está em **frames**: a 10 FPS são 1,5 s; em 30 FPS use ~45 para a mesma tolerância.
5. Webcam: `--video 0`.

> **Privacidade:** não publique no GitHub vídeos com pessoas reconhecíveis (o `.gitignore` já bloqueia
> `dados/*.mp4`). Publique só trechos com rostos borrados, e peça autorização para gravar.

## 2b. Detector e tracker: YOLO + ByteTrack (padrão) × clássico

O padrão é **YOLO + ByteTrack** (`detector.type: yolo`, `tracker.type: bytetrack`; requer
`pip install ultralytics lap`, já no `requirements.txt`; o modelo `modelos/yolo26n.pt` é baixado
sozinho na 1ª execução). O pipeline clássico continua disponível para comparação:

```bash
python src/main.py --config config_people_detection.yaml                                   # YOLO + ByteTrack
python src/main.py --config config_people_detection.yaml --detector mog2 --tracker kalman  # clássico
python src/main.py --config config_people_detection.yaml --detector yolo --tracker kalman
```

Na interface: painel **"Quem encontra e acompanha as pessoas"**. O detector só troca *quem encontra*
as pessoas; o optical flow (entrada/saída, esquerda/direita) e a contagem continuam os mesmos. Com
YOLO, o MOG2 segue rodando por baixo só para dar ao flow a máscara dos pixels em movimento.
`bytetrack` usa o tracker do Ultralytics e exige `yolo` (precisa da confiança de cada caixa).

Dois ajustes para o ByteTrack funcionar como no artigo (Zhang et al., ECCV 2022):
- com ByteTrack o YOLO entrega caixas a partir de confiança 0,1 (`yolo_track_conf`), porque a 2ª rodada
  de associação usa justamente as caixas fracas (0,1–0,25);
- no Ultralytics a 2ª rodada também multiplica o IoU pela confiança (`fuse_score`), o que a impede de
  associar qualquer caixa fraca; `bytetrack_paper: true` (padrão) faz a 2ª rodada usar só o IoU, como no
  artigo. O `resumo.json` traz `bytetrack_2a_rodada` (quantas associações ela fez).

`people-detection.mp4` (contagem manual: 7 entradas, 0 saídas; 4 foram para a esquerda e 3 para a direita), CPU:

| Detector + tracker | Entradas | Saídas | Esq / Dir | FPS do pipeline | ms detector |
|---|---:|---:|---:|---:|---:|
| MOG2 + Kalman (clássico) | 7 | 0 | 4 / 3 | ~470 | 1,3 |
| YOLO26n + Kalman | 8 | 0 | 4 / 4 | ~37 | 26 |
| YOLO26n + ByteTrack | 7 | 0 | 4 / 3 | ~37 | 26 |

O YOLO separa bem pessoas coladas e não depende do contraste com o fundo, mas é ~13× mais lento em
CPU. Com o nosso Kalman, as caixas sobrepostas das duas mulheres do trio causaram uma troca de ID e
uma contagem a mais; o ByteTrack (que associa também as detecções de baixa confiança) manteve os IDs.

## 3. Pensado para o embarcado

- **ROI + `scale`:** é a otimização mais barata. Medido neste mesmo vídeo (768×576, sandbox com 2 vCPU):

| Configuração | FPS | MOG2 (ms) | Optical flow (ms) |
|---|---:|---:|---:|
| Quadro inteiro, resolução cheia | 26,6 | 10,2 | 25,4 |
| Quadro inteiro, scale 0,5 | 86,3 | 2,6 | 7,3 |
| ROI, resolução cheia | 53,8 | 5,4 | 11,6 |
| **ROI, scale 0,5 (padrão)** | **127,0** | 2,4 | 3,9 |
| ROI, scale 0,35 | 211,1 | 0,9 | 1,7 |

  Com `scale` 0,35 as contagens já mudaram no vídeo de teste (entradas 16 → 11), então 0,5 é o
  ponto de equilíbrio. **Os FPS acima são de um PC, não do embarcado** — medir no hardware final é
  tarefa pendente (o `resumo.json` já traz o tempo por etapa para isso).
- **Modo clássico para o embarcado:** o padrão YOLO + ByteTrack gasta ~26 ms por quadro em CPU de PC
  (num Raspberry Pi seria bem mais). Sem GPU, use `--detector mog2 --tracker kalman`: MOG2 + Kalman +
  LK cabem em um Raspberry Pi ou Jetson.
- **Módulos desacoplados** (`roi`, `detector`, `tracker`, `flow`, `counter`): cada um pode ser medido
  e trocado (ex.: por um detector leve) sem mexer nos outros.
- **`frame_skip`** reduz CPU processando 1 a cada N frames; `scipy` é opcional (há matching guloso);
  use `opencv-python-headless` em dispositivos sem tela.
- **Várias câmeras (futuro):** cada câmera roda seu pipeline e envia só os eventos
  (`camera_id, tempo, direção, pessoas`). A ocupação do prédio é a soma central dos eventos.

## 4. Validação e resultados

**a) Vídeo sintético com ground truth exato** (`tests/test_sintetico.py`): 11 cruzamentos (9
pessoas isoladas e 2 pares lado a lado), em ambos os sentidos, incluindo pessoas se cruzando em
sentidos opostos, ruído de sensor e variação de luz.

| | Entradas | Saídas |
|---|---:|---:|
| Ground truth | 7 | 6 |
| Sistema | 7 | 6 |

O flow concordou com a geometria em 11/11 eventos. Mostrou também uma limitação real (seção 5).
É um cenário feito por nós: prova que a lógica funciona, **não** mede a precisão em vídeo real.

**b) `vtest.avi` (cena externa, perspectiva forte, mais gente que numa porta):** 795 frames,
29 eventos (16 entradas, 17 saídas). O flow confirmou 27, houve 1 conflito e 1 sem flow suficiente.
**Isso mede consistência entre geometria e flow, não acurácia:** ainda não há contagem manual
desse vídeo. Serve como _smoke test_ em dados reais.

**c) A fazer (obrigatório para a análise de resultados):** anotar manualmente as entradas/saídas de
um trecho do vídeo da porta e comparar com o `eventos.csv` (erro absoluto e % de erro).

## 5. Limitações conhecidas

- **Oclusão e ID switch:** quando duas pessoas se cruzam, o MOG2 funde as duas em um blob e os IDs
  podem trocar. No teste sintético a contagem sobreviveu (o `max_age` segura o track durante a
  fusão), mas o ID não é garantido. Câmera vertical reduz o problema.
- **Estimativa de grupos é heurística:** a razão largura/altura mede o blob, não conta cabeças.
  Medido no `vtest`: mediana do w/h de pedestres isolados = 0,38; p90 = 0,59 (`aspect_trigger`
  0,7 fica entre o p90 e o p95 de 0,75). Pessoas em fila indiana (uma atrás da outra) não aumentam a largura.
- **Background subtraction:** pessoa parada vira fundo com o tempo (`learning_rate` baixo ajuda),
  e mudanças de luz, sombras fortes e reflexos em porta de vidro geram falsos positivos.
- **Só vê dentro do campo de visão:** "origem" e "destino" significam o lado da linha, não o
  caminho completo da pessoa pelo prédio.
- **Ocupação acumula erro** (seção 1).
- O `calibrar.py` usa janela do OpenCV e não foi exercitado no ambiente de desenvolvimento (sem tela).

## 6. Estrutura

```text
├── README.md
├── config.yaml                # ROI, linha, parâmetros de cada etapa
├── requirements.txt
├── src/  main.py  interface.py  pipeline.py
│         roi.py  detector.py  tracker.py  flow.py  counter.py
│         calibrar.py  gerar_video_sintetico.py
├── tests/test_sintetico.py    # ground truth exato
├── dados/                     # vídeos (fora do git)
├── resultados/                # saídas e vídeos de demonstração
└── apresentacao/              # link/arquivo do vídeo da equipe
```

## 7. Próximos passos

1. Gravar e calibrar na porta real; anotar manualmente um trecho e medir o erro.
2. Medir FPS e temperatura no hardware embarcado escolhido.
3. Comparar com um detector de Deep Learning leve (complementar, como permite o enunciado).
4. Heatmap de fluxo com dense optical flow (Farnebäck) para análise offline.
5. Segunda câmera e agregação central dos eventos.
