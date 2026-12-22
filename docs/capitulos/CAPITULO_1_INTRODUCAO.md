# 1 INTRODUÇÃO

A formação universitária em Computação exige tanto domínio técnico de desenvolvimento de software quanto capacidade de conduzir investigações científicas rigorosas (WAZLAWICK, 2014). Na graduação, essa exigência concentra-se no Trabalho de Conclusão de Curso (TCC) e na Iniciação Científica, etapas em que o estudante precisa identificar lacunas de conhecimento, formular hipóteses falseáveis e definir procedimentos empíricos de validação (BERNDTSSON et al., 2008).

Este trabalho apresenta a concepção, a implementação e a avaliação exploratória de um **agente conversacional unificado em três etapas sequenciais** — combinando entrevista socrática desacoplada da busca vetorial, síntese estruturada em PDF e diálogo metodológico pós-estratégia apoiado em *Retrieval-Augmented Generation* (RAG) — voltado a apoiar estudantes na delimitação temática e na estruturação preliminar de pesquisas científicas.

## 1.1 Contextualização e Motivação

Embora cursos de Computação, como os do Centro de Informática da Universidade Federal de Pernambuco (CIn/UFPE), consolidem habilidades sólidas de programação e engenharia, a escrita e o método científico costumam ser trabalhados de forma tardia na graduação (DUGAN JR.; POLANSKI, 2006). Na prática, isso gera dois gargalos recorrentes:

* **Bloqueio temático (*página em branco*):** dificuldade de transformar interesses amplos em perguntas investigáveis e de distinguir a construção de um sistema de uma pesquisa científica dotada de hipótese e validação (WAZLAWICK, 2014);
* **Sobrecarga docente:** orientadores dedicam reuniões preliminares repetitivas ao enquadramento básico de temas ainda imaturos antes que o estudante possa avançar no projeto.

O uso direto de *chatbots* genéricos baseados em Modelos de Linguagem de Grande Escala (*Large Language Models* – LLMs) não resolve adequadamente esse cenário. Ferramentas abertas tendem a entregar respostas prontas que reduzem o protagonismo reflexivo do aluno (LIU, R. et al., 2024), incorrem em alucinações conceituais ou bibliográficas (JI et al., 2023; ZHANG et al., 2023) e sofrem distração contextual quando trechos de manuais são inseridos prematuramente durante a ideação (SHI et al., 2023).

## 1.2 Problema de Pesquisa, Escopo e Limites do Estudo

Diante desse cenário, formula-se a seguinte pergunta norteadora:

> *Como um agente conversacional unificado — que desacopla o afunilamento socrático da busca vetorial e integra RAG apenas no diálogo metodológico pós-estratégia — apoia a superação do bloqueio temático inicial e a estruturação preliminar de propostas de pesquisa?*

Por transparência científica, antecipam-se desde a abertura as **delimitações exatas deste estudo** (retomadas nas Seções 3.5 e 6.3):

* **O que este trabalho demonstra:** (i) viabilidade arquitetural de um fluxo web em três etapas com desacoplamento entre entrevista socrática e RAG; (ii) evolução estrutural verificável dos Documentos Estratégicos gerados entre os Ciclos 2 e 3 da *Design Science Research* (`E1–E5`); (iii) avaliação exploratória e descritiva de aceitação tecnológica (TAM) e facilidade de interação; e (iv) evidências qualitativas reais dos relatos discentes e das consultas ao RAG no diálogo pós-estratégia.
* **O que este trabalho não reivindica provar:** não se alega **significância estatística nem generalização populacional**, pois, diante de uma amostra exploratória reduzida e não probabilística por conveniência (`n = 14`), sem grupo de controle externo, heterogênea entre ciclos da DSR e insuficiente tanto para aproximações normais/paramétricas (`n < 30`) quanto para modelagem estrutural do TAM (MARANGUNIĆ; GRANIĆ, 2015), optou-se deliberadamente por análise descritiva e qualitativa. Tampouco se afirma que o agente comprova **aprendizagem autônoma retida** sem o auxílio da IA ou substitui a avaliação substantiva de orientadores humanos; a verificação estrutural `E1–E5` audita exclusivamente a completude dos planos co-construídos sob mediação da ferramenta.

## 1.3 Objetivos

### 1.3.1 Objetivo Geral

Projetar, implementar e avaliar de forma exploratória um agente conversacional web baseado em diálogo socrático desacoplado e RAG pós-estratégia para apoiar a delimitação temática e a estruturação metodológica preliminar de pesquisas acadêmicas.

### 1.3.2 Objetivos Específicos

1. **Conceber o fluxo dialógico socrático desacoplado:** estruturar turnos progressivos com quatro alternativas clicáveis e entrada livre, sem consulta vetorial durante a coleta, reduzindo latência e ruído contextual;
2. **Construir e indexar a base metodológica para RAG:** processar e vetorizar `21` obras de referência em metodologia científica no banco vetorial ChromaDB para sustentar o diálogo pós-estratégia;
3. **Implementar o artefato web integrado:** desenvolver a aplicação em Python/Streamlit com síntese de Documento Estratégico em Markdown, compilação tipográfica em PDF (`FPDF2`) e rastreabilidade no Google Cloud Firestore;
4. **Avaliar empiricamente o artefato em caráter exploratório:** conduzir avaliação descritiva, estrutural e qualitativa (`n = 14` válidos, triados de `16` submissões) combinando o Modelo de Aceitação Tecnológica (TAM), *checklist* estrutural (`E1–E5`), telemetria no Firestore e auditoria das consultas reais ao RAG.

## 1.4 Relevância e Contribuições

O trabalho contribui na interseção entre Engenharia de Software, Inteligência Artificial Aplicada à Educação e Metodologia Científica ao disponibilizar um artefato com código-fonte aberto (<https://github.com/jrsm-hub/Agente_IA>), construído sobre bibliotecas *open-source* e integrado a APIs comerciais de LLM e persistência em nuvem. Como tanto a entrevista socrática e a síntese estruturada quanto a maior parte das `21` obras indexadas no RAG tratam de metodologia científica geral (ao lado de manuais específicos de Computação), o estudo também investiga de modo exploratório sua extensibilidade a estudantes de outros cursos de graduação.

## 1.5 Organização da Monografia

Além desta Introdução, o trabalho organiza-se em cinco capítulos:

* **Capítulo 2** apresenta os fundamentos teóricos (LLMs, alucinações, RAG, questionamento socrático, DSR e TAM) e compara o artefato a oito trabalhos relacionados recentes (`2024–2026`);
* **Capítulo 3** detalha os três ciclos da DSR, o enquadramento exploratório (`n = 14`), a derivação bibliográfica do *checklist* `E1–E5` e o protocolo de análise descritiva e qualitativa;
* **Capítulo 4** descreve a arquitetura unificada em três etapas, o *pipeline* RAG de `21` obras, o motor tipográfico em PDF e a persistência no Firestore;
* **Capítulo 5** apresenta a triagem amostral, a aceitação descritiva (TAM), a evolução estrutural `E1–E5` com excertos reais dos Ciclos 2 e 3, a telemetria, a auditoria qualitativa das quatro consultas reais ao RAG e a análise dos relatos abertos;
* **Capítulo 6** sintetiza o atendimento aos objetivos, a demonstração dos diferenciais frente à literatura, as limitações reconhecidas e os trabalhos futuros.

## Referências Bibliográficas Citadas neste Capítulo

BERNDTSSON, Mikael et al. **Thesis Projects**: A Guide for Students in Computer Science and Information Systems. 2. ed. London: Springer, 2008.

DUGAN JR., Robert F.; POLANSKI, Virginia G. Writing for Computer Science: A Taxonomy of Writing Tasks and General Advice. **Journal of Computing Sciences in Colleges**, v. 21, n. 6, p. 191-203, 2006.

JI, Ziwei et al. Survey of Hallucination in Natural Language Generation. **ACM Computing Surveys**, v. 55, n. 12, p. 1-38, 2023.

LIU, Rongxin et al. Teaching CS50 with AI: Leveraging Generative Artificial Intelligence in Computer Science Education. In: **Proceedings of the 55th ACM Technical Symposium on Computer Science Education (SIGCSE 2024)**. New York: ACM, v. 1, p. 750-756, 2024. DOI: 10.1145/3626252.3630938.

MARANGUNIĆ, Nikola; GRANIĆ, Andrina. Technology acceptance model: a literature review from 1986 to 2013. **Universal Access in the Information Society**, v. 14, p. 81-95, 2015. DOI: 10.1007/s10209-014-0348-1.

SHI, Freda et al. Large Language Models Can Be Easily Distracted by Irrelevant Context. In: **Proceedings of the 40th International Conference on Machine Learning (ICML 2023)**. PMLR, v. 202, p. 31210-31227, 2023.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.

ZHANG, Yue et al. **Siren's Song in the AI Ocean**: A Survey on Hallucination in Large Language Models. arXiv preprint arXiv:2309.01219, 2023. DOI: 10.48550/arXiv.2309.01219.
