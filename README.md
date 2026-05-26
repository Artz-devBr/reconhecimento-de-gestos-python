# Detector de Gestos e Expressões

## Objetivo do Projeto

Este projeto cria um software de interação humano-computador baseado em visão. O sistema monitora o usuário em tempo real pela câmera, interpreta expressões faciais e gestos manuais e transforma esses movimentos em gatilhos para acionar ações de saída.

## Conceito de Funcionamento

O sistema resolve três grandes desafios conceituais:

- Captura e vetorização (entrada): lê o frame da câmera e converte o vídeo em dados estruturados.
- Camada de lógica/classificação (processamento): usa MediaPipe Tasks Holistic para extrair landmarks e aplica regras de gesto e expressão.
- Barramento de ações (saída): dispara uma ação ou comando quando um padrão reconhecido é detectado.

## Fluxo lógico do sistema

O projeto implementa um loop em tempo real com as seguintes etapas:

1. Inicialização
   - Valida o acesso à câmera e carrega o modelo `holistic_landmarker.task`.
2. Captura (input)
   - Lê o frame atual da câmera, espelha a imagem e prepara o RGB.
3. Rastreamento geométrico
   - Executa `HolisticLandmarker.detect_for_video()` para obter landmarks de face e mãos.
4. Análise comportamental (lógica)
   - Aplica regras simples de distância e posição para classificar gestos e expressões.
5. Execução da ação (output)
   - Dispara o comando associado ao gesto ou feição detectada.
6. Reinicialização do ciclo
   - Continua para o próximo frame até o usuário pressionar `ESC`.

## Gestos e expressões detectados

O projeto detecta atualmente os seguintes padrões de mão e rosto:

- `Mão aberta`
  - Detectado quando todos os dedos estão estendidos.
  - Ação prevista: exibir painel de status.

- `Punho fechado`
  - Detectado quando nenhum dedo está estendido.
  - Ação prevista: preparar comando de bloqueio.

- `Indicador apontando`
  - Detectado quando apenas o dedo indicador está estendido.
  - Ação prevista: selecionar um item visual.

- `Paz detectada`
  - Detectado quando os dedos indicador e médio estão estendidos e os outros dedos estão fechados.
  - Ação prevista: ativar modo colaborativo.

- `Polegar para cima detectado`
  - Detectado quando o polegar está levantado e os outros dedos estão fechados.
  - Ação prevista: confirmar ou aceitar uma ação.

- `Polegar para baixo detectado`
  - Detectado quando o polegar está apontando para baixo e os outros dedos estão fechados.
  - Ação prevista: rejeitar ou cancelar uma tarefa.

- `OK detectado`
  - Detectado quando a ponta do polegar e a ponta do indicador se aproximam.
  - Ação prevista: validar entrada ou ajuste.

- `Pinça detectada`
  - Detectado quando a ponta do polegar e do indicador estão próximas.
  - Ação prevista: iniciar seleção precisa.

- `Sorriso detectado`
  - Detectado a partir da razão entre largura e altura da boca.
  - Ação prevista: confirmar uma ação.

- `Boca aberta detectada`
  - Detectado quando a abertura vertical da boca ultrapassa um limiar.
  - Ação prevista: acionar assistente de voz.

- `Piscadela esquerda detectada`
  - Detectado quando o olho esquerdo está fechado e o olho direito permanece aberto.
  - Ação prevista: comando rápido.

- `Piscadela direita detectada`
  - Detectado quando o olho direito está fechado e o olho esquerdo permanece aberto.
  - Ação prevista: alternar foco.

- `Olhos fechados detectados`
  - Detectado quando ambos os olhos ficam fechados.
  - Ação prevista: pausar ou suspender o monitoramento.

- `Olhos arregalados detectados`
  - Detectado quando ambos os olhos estão muito abertos.
  - Ação prevista: sinal de atenção ou alerta.

- `Sobrancelhas levantadas detectadas`
  - Detectado quando as sobrancelhas sobem acima do ponto superior dos olhos.
  - Ação prevista: exibir sugestão ou dica.

### O que pode ser feito

Atualmente, o sistema entrega um conjunto amplo de ações de saída. Essas ações são exibidas no console e podem ser substituídas ou estendidas no código.

O `main.py` já fornece uma estrutura de mapeamento de ações (`InteractionEngine.action_handlers`) que permite:

- Adicionar novas respostas para gestos existentes
- Criar novos gestos baseados em landmarks de mão ou rosto
- Mapear detecções para comandos do sistema, UI ou automações

Para documentar mais gestos, você pode usar os landmarks capturados pelo MediaPipe Holistic e definir regras adicionais em `detect_hand_gesture` ou `detect_face_expression`.

## Requisitos

- Python 3.8+
- OpenCV
- MediaPipe 0.10.x

## Instalação

1. Navegue até a pasta do projeto:

```powershell
cd C:\Users\arthu\detector_gestos
```

2. Crie e ative um ambiente virtual (recomendado):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Instale as dependências:

```powershell
python -m pip install -r requirements.txt
```

## Arquivo de modelo

O projeto usa o modelo `holistic_landmarker.task`, que já deve estar no diretório do projeto.

## Execução

```powershell
python main.py
```

## Uso

- A janela exibirá o vídeo da câmera e os pontos detectados.
- O sistema tentará identificar gestos da mão e expressões faciais.
- Pode detectar e exibir múltiplas ações simultâneas.
- Quando um padrão for reconhecido, as ações correspondentes serão exibidas no console.
- Pressione `ESC` para encerrar.

## Personalização de ações

No arquivo `main.py`, as ações são mapeadas em `InteractionEngine.action_handlers`.
Cada entrada desse dicionário refere um texto de detecção a um método de saída.

Exemplo:

- `'Mão aberta detectada'`: chama `action_open_hand()`
- `'Sorriso detectado'`: chama `action_smile()`

Para personalizar, modifique ou adicione métodos como `action_open_hand` e atualize `action_handlers`.

## Reconhecimento LIBRAS

O projeto agora inclui um módulo de reconhecimento de letras do alfabeto LIBRAS usando heurísticas de landmarks da mão.

- Cada letra é retornada como `LIBRAS: X` no console e no texto sobre o vídeo.
- As regras são baseadas nas posições relativas dos dedos e na forma geral da mão.
- Letras como `J` e `Z` dependem de orientação estática e podem ser menos estáveis do que sinais fixos.

## Observações

Este protótipo já está adaptado para a API atual do MediaPipe Tasks e usa o modelo `holistic_landmarker.task` para detecção em vídeo. As regras podem ser ampliadas para novos gestos e ações personalizadas.
