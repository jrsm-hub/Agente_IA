# 6 CONCLUSÃO E TRABALHOS FUTUROS

Este trabalho projetou, implementou e avaliou de forma exploratória um agente conversacional unificado em três etapas — entrevista socrática desacoplada (`COLETA`), síntese de Documento Estratégico em PDF (`GERACAO`) e diálogo metodológico pós-estratégia apoiado em RAG (`DIALOGO_ABERTO`) — para auxiliar estudantes na delimitação temática e na estruturação preliminar de pesquisas científicas.

Retomando a pergunta norteadora e respeitando o escopo delimitado desde o Capítulo 1, os resultados descritivos, estruturais e qualitativos (`n = 14` válidos, triados de `16` submissões) indicam que a arquitetura atende de forma promissora ao desafio da página em branco: observou-se alta aceitação descritiva (TAM com mediana `5,0` e concordância entre `89,3%` e `95,2%`), ampla adesão aos botões guiados (`90,5%`), evolução estrutural integral dos documentos gerados entre os Ciclos 2 e 3 (`0/4 → 10/10` em `E1–E5`) e respostas coerentes nas quatro consultas reais ao RAG. **Por tratar-se de amostra exploratória reduzida e não probabilística por conveniência (`n = 14`), insuficiente para aproximações paramétricas (`n < 30`) ou modelagem estrutural do TAM, não se reivindica significância estatística nem generalização populacional.**

## 6.1 Atendimento aos Objetivos Específicos

1. **Conceber o fluxo dialógico socrático desacoplado:** implementado na fase `COLETA` (`T = 0,8`, sem RAG), com quatro botões clicáveis e texto livre (`90,5%` das `211` entradas via botões; `ID2 = 4,71`);
2. **Construir e indexar a base metodológica para RAG:** `21` obras de referência processadas em `5.839` fragmentos (`3.072` dimensões) no ChromaDB e acionadas na fase `DIALOGO_ABERTO` (`k = 3`);
3. **Implementar o artefato web integrado:** aplicação em Python/Streamlit com FPDF2 (*cache* e margem de `3,5 mm`), resiliência a `HTTP 429/503` (`gemini-3.5-flash-lite` + *fallback* `gemini-3.8-flash`) e rastreabilidade no Firestore;
4. **Avaliar empiricamente em caráter exploratório:** executada coleta em três etapas (`n = 14` válidos, incluindo `4` cursos externos à Computação) com TAM descritivo, auditoria `E1–E5`, telemetria e análise qualitativa real do RAG e dos relatos abertos.

## 6.2 Demonstração dos Diferenciais frente aos Trabalhos Relacionados

Consolidando o posicionamento do Quadro 2.1, cada um dos quatro diferenciais propostos foi sustentado por evidência concreta:

1. **Baixo atrito cognitivo para iniciantes** (vs. *CoQuest*, *IdeaSynth* e *ResearchAgent*, voltados a pesquisadores experientes): `71,4%` iniciaram nos Níveis `0–1`, `90,5%` interagiram pelos botões (`87,9%` sem o *outlier* `P01`), `ID1` obteve `100%` de concordância, `PEOU1 = 4,79` e `10/14` relatos destacaram a saída da página em branco;
2. **Desacoplamento arquitetural entre ideação e RAG** (vs. *Socratic RAG* acoplado e Favero et al. (2024) sem RAG): redução da latência inicial de `3,5–4,8 s` para `~1,2 s` (`TTFT` em desenvolvimento), extensibilidade interdisciplinar comprovada no Ciclo 3 (`5/5` em `E1–E5` nos `4` cursos externos) e quatro consultas reais ao RAG ancoradas em Prodanov e Freitas (2013), Wazlawick (2014) e Traina e Traina Jr. (2009) sem alucinações graves;
3. **Entrega acionável pronta para orientação** (vs. *CoQuest*, restrito à pergunta, e Si, Yang e Hashimoto (2024), com desafios de viabilidade): salto objetivo de **`0/4` (Ciclo 2) para `10/10` (`100%`, Ciclo 3)** nos critérios `E1–E5` (com evidência textual direta no Quadro 5.1), acompanhado de `100%` de concordância em `PU2` (segurança nos próximos passos);
4. **Avaliação transparente por triangulação comportamental** (vs. estudos baseados apenas em autorrelato): o cruzamento Forms × Firestore filtrou `2` sessões incompletas (`P06`, `P14`), expôs o efeito halo em `RAG1–RAG3` (`4,56` vs. `4,58`) e identificou a necessidade de barra de progresso (`P01 = 62`, `P12 = 26`).

## 6.3 Limitações do Estudo

1. **Amostra exploratória reduzida, heterogeneidade de versão e perfil letivo (`L1`):** `n = 14` voluntários por conveniência (majoritariamente UFPE; `85,7%` via `@ufpe.br`), abaixo do limiar prático para aproximações normais/paramétricas (`n < 30`) e modelagem estrutural do TAM, o que inviabiliza inferência populacional e generalização; soma-se a isso a heterogeneidade entre `4` sessões do Ciclo 2 e `10` do Ciclo 3 e a ausência de registro do período letivo dos estudantes (coletou-se apenas curso, nível de clareza, obstáculo percebido e experiência prévia em pesquisa);
2. **Ausência de grupo de controle externo (`L2`):** não isola integralmente a reflexão promovida pelo próprio preenchimento do formulário;
3. **Escopo do *checklist* `E1–E5` (`L3`):** avalia presença estrutural nos planos mediados pela IA — não originalidade científica aprofundada nem aprendizagem autônoma retida sem o agente;
4. **Baixo acionamento do RAG e efeito halo (`L4`):** apenas `3/14` (`21,4%`) enviaram perguntas na fase `DIALOGO_ABERTO`, enquanto a ausência de opção *"Não utilizei"* em `RAG1–RAG3` produziu médias próximas por efeito halo;
5. **Dependência de APIs externas e falta de barra de progresso (`L5`):** sujeição a oscilações (`HTTP 503`) e sessões estendidas pelo encerramento exclusivamente manual (`P01 = 62`, `P12 = 26`).

## 6.4 Trabalhos Futuros

Em correspondência direta com as cinco limitações identificadas, propõem-se cinco frentes evolutivas:

1. **Validação ampliada em versão estável e registro do período letivo (`L1`):** ampliar a coleta para amostras maiores (`n ≥ 30`, idealmente acima de `100` participantes) sobre uma única versão estável do artefato, incluindo o período acadêmico no formulário e viabilizando testes inferenciais e modelagem estrutural TAM (MARANGUNIĆ; GRANIĆ, 2015);
2. **Experimento controlado com grupo de comparação (`L2`):** conduzir estudo com grupo de controle externo (comparando o agente frente a estudantes apoiados apenas por roteiro estático ou *chatbots* convencionais), isolando o efeito da própria reflexão guiada;
3. **Avaliação docente às cegas e retenção sem IA (`L3`):** incorporar avaliação às cegas dos Documentos Estratégicos por professores orientadores e aplicar pós-teste diferido sem apoio da IA para aferir aprendizagem metodológica retida;
4. **Mitigação do efeito halo e estímulo ativo ao diálogo RAG (`L4`):** incluir a alternativa explícita *"Não utilizei"* nos itens `RAG1–RAG3` do questionário e acrescentar na interface um convite contextual para consulta ao acervo bibliográfico após a geração do documento;
5. **Soberania institucional, evolução da UX e módulo estrito (`T = 0,0`) (`L5`):** avaliar modelos *open-weights* em servidor institucional para eliminar falhas de APIs comerciais (`HTTP 503`), adicionar barra visual de progresso (`P13`) e modo de debate aberto (`P10`), calibrar temperatura menor (`T = 0,2–0,4`) na geração do documento, consolidar e avaliar em separado o módulo autônomo de auditoria de PDFs/TXTs externos sob `T = 0,0` via *LLM-as-a-Judge* (RIBEIRO NETO et al., 2026) e acompanhar conversões semestrais em TCCs e PIBICs aprovados.

## Referências Bibliográficas Citadas neste Capítulo

MARANGUNIĆ, Nikola; GRANIĆ, Andrina. Technology acceptance model: a literature review from 1986 to 2013. **Universal Access in the Information Society**, v. 14, p. 81-95, 2015. DOI: 10.1007/s10209-014-0348-1.

RIBEIRO NETO, Luiz Gomes et al. RAG e Gamificação no Ensino de MLOps: Avaliação da Precisão e Relevância de um Chatbot Educacional por "LLM as Judge". In: **XL Simpósio Brasileiro de Engenharia de Software (SBES 2026)**. Porto Alegre: SBC, p. 1498-1501, 2026. DOI: 10.5753/sbes.2026.28943.
