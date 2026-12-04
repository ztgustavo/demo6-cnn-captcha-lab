# Lab Interativo — Demo 6: CNN Multirrótulo e Avaliação Defensiva de CAPTCHA

Aplicação web interativa (Streamlit) criada como material complementar de estudo para a **Aula 3 — Artificial Intelligence & Robotics Trends** (MBA em Cyber Security — FIAP).

## Créditos, Uso Responsável e Direitos Autorais
- **Material original:** Prof. Dr. Ahirton Lopes — [ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends)
- **Notebook base:** [Notebooks/Demo6_CNN_reCAPTCHA.ipynb](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo6_CNN_reCAPTCHA.ipynb)
- **Referências:** Goodfellow et al. (2013, arXiv:1312.6082); base `ReCAPTCHAv2-29k` (`nobodyPerfecZ/recaptchav2-29k`, Hugging Face).
- **Uso estritamente defensivo e educacional:** este laboratório avalia as métricas de uma CNN treinada em imagens estáticas públicas. **Não** se conecta a nenhum serviço, **não** automatiza navegadores, **não** redistribui imagens protegidas por direitos autorais e **não** distribui pesos treinados do modelo.

## O que você pode explorar no laboratório
- **Tour Guiado em 8 passos (`🧭 Tour Guiado`):** percorre a página inteira ligando cada conceito de Deep Learning às tabelas e gráficos reais.
- **Três perguntas, três acurácias:** veja como a mesma CNN apresenta `92,7%` por rótulo, `70,3%` de acerto exato (5/5) e `51,7%` de passagem em desafios `3×3` simulados — e como a taxa varia de `77,3%` (`hydrant`) a `14,4%` (`car`).
- **Exercícios 1 a 4 ao vivo:** compare os 3 modelos treinados (`CNN Padrão`, `Class Weight` para `car` e `Data Augmentation`), ajuste os 5 limiares por classe em tempo real e simule grades `3×3` (`k=9`), `4×3` (`k=12`) e `4×4` (`k=16`).
- **Raio-X da CNN:** experimente filtros `Conv2D(3×3)`, `ReLU`, `MaxPooling2D(2×2)`, rotação/espelhamento (`RandomFlip`/`RandomRotation`) e a diferença entre `Sigmoid` (multirrótulo) e `Softmax` (multiclasse) sobre cenas geométricas sintéticas originais.
- **Guia de Estudo & Quiz (`📘`):** 3 abas completas com explicações acessíveis e 6 perguntas de múltipla escolha.

## Rodar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Licença
Distribuído sob licença [MIT](LICENSE).
