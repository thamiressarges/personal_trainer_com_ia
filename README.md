# 🏋️ Personal Trainer com IA

Projeto de visão computacional que utiliza **Python, OpenCV e MediaPipe** para detectar poses humanas, analisar movimentos corporais e realizar a contagem automática de flexões de braço (*push-ups*).

A aplicação utiliza uma interface desenvolvida com Streamlit para exibir o vídeo processado, os pontos de referência do corpo (*landmarks*), os ângulos das articulações e a quantidade de repetições realizadas.

## 🚀 Funcionalidades

- **Detecção de pose humana:** utiliza o MediaPipe Pose Landmarker para identificar pontos de referência do corpo.
- **Desenho dos landmarks:** permite visualizar o esqueleto e as articulações detectadas.
- **Cálculo de ângulos:** calcula os ângulos das articulações para analisar os movimentos.
- **Contagem automática de flexões:** identifica as etapas do movimento e contabiliza as repetições.
- **Processamento de vídeo:** utiliza OpenCV para captura e processamento dos frames.
- **Interface interativa:** desenvolvida com Streamlit para exibição dos resultados em tempo real.

## 🛠️ Tecnologias utilizadas

- Python
- OpenCV
- MediaPipe
- NumPy
- Streamlit
- Threading
- Queue

## 📂 Estrutura do projeto

```text
personal_trainer_com_ia/
│
├── pose_landmarker_full.task
├── personal_ia.py
├── app.py
├── flexoes.mp4
├── requirements.txt
└── README.md
```

## ⚙️ Instalação e execução

### 1. Clone o repositório

```bash
git clone URL_DO_REPOSITORIO
```

### 2. Entre na pasta do projeto

```bash
cd personal_trainer_com_ia
```

### 3. Crie um ambiente virtual

```bash
python -m venv venv
```

### 4. Ative o ambiente virtual

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### 5. Instale as dependências

```bash
pip install -r requirements.txt
```

### 6. Execute a aplicação

```bash
streamlit run app.py
```

## 🧠 Como funciona

O projeto utiliza o MediaPipe para detectar os landmarks do corpo humano durante a execução do exercício.

A partir dos pontos detectados, são calculados os ângulos das articulações, principalmente dos cotovelos e quadris.

Com base nesses ângulos, o sistema identifica as transições entre as fases do movimento:

- **Preparação:** identifica quando o usuário está na posição inicial.
- **Descida:** identifica quando os cotovelos começam a flexionar.
- **Subida:** identifica quando os braços retornam à posição estendida.
- **Contagem:** contabiliza as repetições concluídas.

O processamento dos frames acontece em uma thread separada, utilizando uma fila (*Queue*) para compartilhar os resultados com a interface Streamlit.

## 📌 Objetivo

Desenvolver uma aplicação de visão computacional capaz de analisar exercícios físicos, identificar movimentos corporais e automatizar a contagem de repetições, servindo como base para um futuro personal trainer virtual com inteligência artificial.

## 👨‍💻 Autor

Desenvolvido como projeto de estudo em Inteligência Artificial, Visão Computacional e Processamento de Imagens.
