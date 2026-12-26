**Prompts de implementação — consultas ambientais com SerproLLM**

Use o contexto comum uma vez e, depois, envie os prompts numerados em ordem. Cada etapa deve produzir uma entrega utilizável e validada; não é necessário enviar tudo de uma vez. Execute no workspace do novo projeto `sbsr_2027`, que contém `script_exemplo/exemplo_uso_serprollm.py`, e disponibilize também `PLANEJAMENTO.md`. Os arquivos de planejamento podem ser mantidos em `docs/sbsr_2027/`.

Os prompts abaixo não contêm credenciais. Configure valores reais localmente quando a implementação criar o contrato de configuração. Não cole senhas em prompts destinados ao repositório.

**Contexto comum — cole antes da primeira etapa**

```text
Vamos implementar o projeto de pesquisa “Consultas em português sobre mudanças ambientais, com respostas calculadas e verificáveis”, para o SBSR 2027.

Leia AGENTS.md aplicáveis e o documento PLANEJAMENTO.md disponibilizado para o projeto. Preserve o conteúdo existente. O projeto é distinto do experimento SAR anterior. Trabalhe no workspace do projeto sbsr_2027; se o diretório atual for outro repositório, identifique essa condição antes de alterar arquivos dele.

Fontes disponíveis:
1. PostgreSQL/PostGIS: tabelas sbsr.municipios e sbsr.uf. A primeira contém códigos e nomes municipais, UF, região, area_km2 e geom; a segunda contém códigos/nomes das UFs, região, area_km2 e geom. Descubra os tipos e SRIDs reais. Todos os acessos a essas tabelas são somente leitura.
2. MapBiomas Coleção 11, anos candidatos 2015 a 2025, inclusive. Base: https://storagegw.estaleiro.serpro.gov.br/mapbiomas. Arquivos: brazil_coverage-col{colecao}_{ano}.tif. Versão do esquema do catálogo: mapbiomas-catalogo-v1. Confirme cada ano: o padrão de URL não comprova disponibilidade.
3. Legenda oficial: https://brasil.mapbiomas.org/wp-content/uploads/sites/3/2026/08/CodigosDeLegenda_LegendCodes_MapBiomas_Brazil_Collection11_PDF.pdf. Há um CSV correspondente em https://brasil.mapbiomas.org/wp-content/uploads/sites/3/2026/08/legend_code_mapbiomas_brazil_collection_11.csv; confira divergências com o PDF.
4. Exemplo de integração: script_exemplo/exemplo_uso_serprollm.py. Estude-o sem executar a aplicação de análise de imagens e sem exibir segredos. Ele demonstra OAuth2 client_credentials e POST /chat/completions. Este projeto utiliza apenas texto.

Decisões de escopo:
- Começar com uma UF configurável, inicialmente RN, municípios dessa UF e par de anos 2015–2025, se os dados estiverem acessíveis.
- Validar primeiro poucos municípios/recortes; somente depois processar o universo completo da UF para rankings.
- Pré-calcular áreas em lote e armazená-las em Parquet/DuckDB locais. Não criar ou alterar objetos no banco de origem.
- O SerproLLM interpreta perguntas e gera plano JSON tipado; funções permitidas e consultas parametrizadas calculam os números. Não executar SQL/Python/shell produzido pelo modelo.
- Usar malha territorial fixa e versionada entre os anos; área física dos pixels e fração de interseção documentadas; distinguir NoData de zero real.
- Materializar áreas anuais e áreas comparáveis no suporte válido comum do par de anos. Não confundir redução líquida de classe com perda bruta, desmatamento ou causa.
- Toda resposta deve conter evidências, unidade, denominador quando aplicável, classe, território, período, coleção/revisão e identificação da execução.
- Ambiguidade exige esclarecimento; falta de dados e erro técnico não são a mesma coisa.

Credenciais e privacidade:
- Não incluir host privado, usuário, senha, client_secret, tokens ou URLs assinadas em código, documentação versionada, testes, saída de ferramentas ou logs.
- Usar .env local ignorado ou cofre; .env.example contém apenas placeholders. Não ler nem exibir valores de um .env existente.
- Não alterar as tabelas de origem, criar extensões/usuários/índices nem executar comandos de escrita nesse banco.
- Não modificar o arquivo de exemplo; extrair o contrato de integração em módulo próprio. TLS verificado e CA corporativa configurável.

Forma de trabalhar:
- Implemente apenas a etapa solicitada, respeitando contratos das anteriores; não entregue só um esqueleto quando for possível completar a etapa.
- Registre decisões e limitações em docs/ESTADO_IMPLEMENTACAO.md e docs/DECISOES.md, com comandos reproduzíveis e próximos passos.
- Faça testes relevantes para erros geoespaciais, semânticos, de cálculo, autenticação e integração. Identifique claramente testes sintéticos, mocks e testes reais.
- Se a rede ou as credenciais estiverem indisponíveis, complete a parte independente e registre o bloqueio exato, sem fabricar resultados ou dizer que uma integração foi testada.
- Não retreinar modelos, instalar infraestrutura distribuída ou adicionar serviços complexos sem necessidade demonstrada.
```

**Prompt 0 — estrutura, contratos e configuração**

```text
Implemente a etapa 0: estrutura do projeto e contratos.

1. Inspecione o workspace e o exemplo de uso do SerproLLM. Identifique o fluxo de autenticação, cabeçalhos, payload textual, tratamento de 401 e formato de resposta. Não presuma suporte a ferramentas nativas, response_format, seed ou JSON Schema no gateway.
2. Crie um pacote Python src/consultas_ambientais, pyproject.toml, CLI inicial e configuração tipada. Use versão de Python compatível com o ambiente disponível; documente e fixe as dependências efetivamente verificadas. Não reutilize o venv do experimento SAR.
3. Separe sources, processing, storage, semantics, llm, queries, answers e evaluation. Defina contratos para catálogo raster, classes, território, qualidade, plano, resultado/evidência e status de resposta. Não implemente funcionalidades fictícias para preencher módulos.
4. Crie .env.example com valores vazios ou placeholders para SOURCE_PG_HOST, SOURCE_PG_PORT, SOURCE_PG_DATABASE, SOURCE_PG_USER, SOURCE_PG_PASSWORD e parâmetros de conexão necessários. Inclua SERPRO_LLM_BASE_URL, SERPRO_LLM_TOKEN_URL, SERPRO_LLM_CLIENT_ID, SERPRO_LLM_CLIENT_SECRET, SERPRO_LLM_TOKEN_AUTH_MODE, SERPRO_LLM_SCOPE, SERPRO_LLM_AUDIENCE, SERPRO_LLM_MODEL, SERPRO_LLM_TIMEOUT e configuração de CA. Valide dependências entre campos sem imprimir valores sensíveis.
5. Crie configuração pública para coleção 11, anos candidatos 2015..2025, bucket, modelo de arquivo, versão do catálogo, UF piloto, anos piloto e limites de recursos. Configure data/cache/artefatos sem segredos fora do Git, mantendo manifests e amostras publicáveis por opção explícita.
6. Defina no contrato os estados respondida, precisa_esclarecimento, fora_do_escopo, dados_indisponiveis e erro_tecnico. Defina operações permitidas: área, participação, comparação temporal, série disponível, comparação territorial e ranking delimitado. Detalhe fórmula e denominador de cada métrica, inclusive base zero e diferença em pontos percentuais.
7. Registre arquitetura, fluxo de dados e comandos iniciais. A primeira entrega não precisa de interface web.

Não faça chamadas reais ao banco/LLM nem downloads grandes nesta etapa. Critério de conclusão: configuração e contratos importam, CLI apresenta ajuda, não há segredos em arquivos novos e as decisões necessárias às etapas seguintes estão registradas. Ao final, mostre arquivos criados, verificações executadas e limitações reais.
```

**Prompt 1 — diagnóstico real das fontes e cliente SerproLLM**

```text
Implemente a etapa 1 usando a configuração já criada: diagnóstico de fontes e cliente reutilizável do SerproLLM.

Banco:
- Leia metadados e amostras pequenas de sbsr.municipios e sbsr.uf em transação somente leitura e com timeout.
- Verifique tipos, códigos IBGE, duplicatas, vínculos com UF, SRID, geometria vazia/inválida e codificação. Investigue a apresentação “SÃ£o Paulo do Potengi” sem alterar a origem ou aplicar recodificação em massa.
- Não despeje geometrias completas nem credenciais nos relatórios. Se a edição territorial não puder ser identificada, registre desconhecida; não a invente.

Bucket:
- Descubra quais anos candidatos existem, distinguindo ausente, sem acesso, timeout e metadados inválidos. Faça requisições limitadas, HEAD quando suportado e um teste real de Range, com limite de bytes e leitura de uma janela pequena.
- Registre banda, dtype, CRS, transformação, resolução, NoData, blocos/COG, tamanho, ETag/Last-Modified quando acessíveis. Não inicie download integral nacional.
- Verifique compatibilidade de grade e produto entre 2015 e 2025. ETag não é hash SHA-256. Preserve a distinção entre versão oficial e identificação do espelho.

SerproLLM:
- Implemente cliente textual baseado no arquivo de exemplo, com client_credentials; basic/body configuráveis; scope/audience opcionais; cache em memória com expires_in, margem de renovação e uma renovação após 401.
- POST /chat/completions com modelo configurado, mensagens textuais, stream=false e parâmetros confirmados no gateway. Valide o texto final sem registrar raciocínio interno eventualmente retornado pelo modelo.
- TLS verificado, CA corporativa opcional, timeout, tratamento de 429/5xx com tentativas limitadas e erros redigidos sem tokens ou corpo sensível. Não desative validação TLS automaticamente.
- Crie modo de diagnóstico opt-in que faça somente uma requisição textual pequena ao modelo configurado. Registre modelo informado/retornado, latência, usage quando existente e suporte observado, sem presumir endpoints adicionais.

Crie relatórios de diagnóstico com campos verificado/pendente/indisponível e data. Teste autenticação e falhas com mocks; só marque integrações reais como verificadas se tiverem sido executadas. Se não houver configuração local, entregue comandos claros para executar após fornecê-la, sem solicitar a publicação de credenciais na conversa.
```

**Prompt 2 — legenda, entidades e semântica das consultas**

```text
Implemente a etapa 2: catálogo semântico versionado.

1. Obtenha a legenda oficial da Coleção 11 e sua representação tabular quando acessível. Registre fontes, hashes, data e eventuais divergências. Não use a legenda de outra coleção. Diferencie códigos de grupos hierárquicos e códigos observados no raster.
2. Modele código, nome, pai, descendentes, aliases, beta e fonte. A expansão de grupos deve gerar união de códigos sem dupla contagem. Não somar área do pai e dos filhos.
3. Comece com Formação Florestal, Pastagem, Área Urbanizada e Rio/Lago/Oceano, conferindo códigos na fonte. Não invente código para NoData, “vegetação nativa” ou “não observado”. Códigos desconhecidos no produto devem gerar diagnóstico explícito.
4. Implemente resolução territorial por código IBGE, nome e UF, com normalização para busca que preserve grafia original. Homônimos e buscas aproximadas com múltiplos candidatos exigem esclarecimento.
5. Modele as diferenças entre área, participação, variação percentual e pontos percentuais; entre diferença líquida e perda bruta; e entre água mapeada e evento de inundação. Termos genéricos como “floresta” podem ser ambíguos entre grupo e classe específica.
6. Crie JSON Schema/Pydantic para plano com operação, escopo, território/candidatos, classe/termo, anos, métrica, unidade, direção e limite; valide contra dados e capacidades disponíveis, não apenas contra o intervalo 2015..2025.
7. Crie uma política de esclarecimento e recusa que distinga ambiguidade, fora do escopo, ausência de dados e falha técnica. Não substitua informações ausentes por estimativas do modelo.

Verifique hierarquia sem dupla contagem, municípios homônimos, nome com acento, município/UF incoerentes, anos faltantes, unidades e ambiguidades de classe. Conclua com catálogo e contrato utilizáveis pelo motor, sem depender de LLM real.
```

**Prompt 3 — estatísticas zonais e materialização do piloto**

```text
Implemente a etapa 3: processamento geoespacial reproduzível, começando por recortes pequenos e depois pelo piloto configurado.

1. Gere snapshot local dos limites necessários, a partir de acesso somente leitura, com códigos como texto, SRID verificado, versão territorial e hashes. Use a mesma malha para ambos os anos. Reparos necessários devem ocorrer na cópia derivada, com diagnóstico e comparação de área; não ocultar reparos que alterem o resultado.
2. Implemente leitura por janelas/blocos, cache, limites de memória/I/O, retomada e chaves idempotentes. Escolha acesso remoto ou staging local conforme o diagnóstico. Não reabra nem baixe o raster nacional para cada município; meça a estratégia antes de expandir.
3. Calcule a área física por classe ponderada pela fração de cobertura do pixel. Escolha método compatível com o CRS real; em grade geográfica não use pixel_count*900. Use biblioteca de interseção fracionária e pesos geodésicos, ou método equivalente documentado e validado. Diferencie cálculo esférico, elipsoidal e cartesiano; não apresente um como se fosse outro.
4. Preserve classes e resolução nativas, sem overviews para área. Alinhamento/reprojeção, se necessário, deve ser explícito e usar tratamento categórico, nunca bilinear sobre códigos.
5. Materialize áreas anuais e qualidade. Para o par 2015–2025, materialize também as duas áreas por classe sobre a interseção das máscaras válidas dos anos. Não usar suporte de observação diferente para medir mudança.
6. Separe NoData, pixels desconhecidos, fora do raster, classe com zero real e unidade não processada. Só produza ranking quando o universo completo tiver sido materializado. Estatística direta de UF e soma de municípios têm proveniências distintas.
7. Grave Parquet e DuckDB locais com esquema/coleção/revisão/malha/método, sem mudar o banco geocode. Os manifests devem registrar fontes, hashes dos insumos utilizados, configurações, versões, cobertura, status e consumo de recursos.
8. Valide em rasters sintéticos pequenos com áreas conhecidas e por um caminho independente em um recorte real, incluindo pixels de borda, duas latitudes, NoData e ausência de classe. Compare conservação de áreas dentro de tolerância definida pelo método. Não crie uma tolerância frouxa apenas para fazer um caso falhar menos.

Primeiro conclua o piloto em poucos municípios. Se passar e houver acesso/recursos dimensionados, processe todos os municípios da UF piloto e os polígonos de UF necessários. Não expanda nacionalmente nesta etapa. Não declare áreas iguais às estatísticas oficiais sem comparação com a mesma revisão, malha e método. Registre resultados reais e pendências.
```

**Prompt 4 — motor determinístico e evidências**

```text
Implemente a etapa 4: consultas verificáveis sem depender de LLM.

1. Consuma apenas planos validados e o armazenamento derivado já materializado. Implemente funções para área, participação, diferença líquida absoluta, variação percentual, série disponível, comparação entre territórios e ranking em universo completo.
2. Execute por SQL parametrizado/templates internos ou funções determinísticas. Nunca execute SQL/expressões/código vindos da pergunta ou da resposta do modelo. Valide limites e escopos antes de consultar.
3. A unidade interna é hectare. Converta para km² e m² de forma explícita. Calcule sem arredondar; arredonde só para apresentação. Base zero resulta em variação percentual null com motivo. Pontos percentuais não são variação percentual.
4. Para comparação entre anos, use areas_comparaveis do par solicitado. Se o par ou a cobertura não existir, responda dados_indisponiveis. Não subtraia automaticamente áreas anuais de suportes distintos. Perda bruta exige matriz de transição e deve ficar indisponível no MVP.
5. Rankings devem identificar métrica, sinal, conjunto de candidatos, cobertura, ordenação e desempate. Em “maior redução”, filtre/ordene reduções corretamente; não retornar aumentos como perdas. Não chamar ranking de RN de ranking do Brasil.
6. Cada resultado deve trazer evidências com território, classe expandida, anos, denominador, valores, unidade, método, execução e fontes. Crie IDs estáveis e registro do plano realmente executado, sem segredos.
7. Renderize a frase quantitativa por template em português e exporte JSON/CSV. Diferencie respondida, esclarecimento, fora do escopo, dados ausentes e erro técnico; um erro técnico não pode virar resposta numérica.

Valide com casos de referência calculados por caminho independente do código de produção: áreas, conversões, base zero, classes agregadas, diferenças, empate em ranking, universo incompleto e anos indisponíveis. Entregue comandos que funcionem com plano JSON e um exemplo real se as etapas anteriores tiverem dados reais disponíveis.
```

**Prompt 5 — interpretação pelo SerproLLM e fluxo ponta a ponta**

```text
Implemente a etapa 5: pergunta em português para plano validado e resultado verificável.

1. Use o cliente SerproLLM já implementado. Versione os prompts de sistema/usuário como arquivos e registre seus hashes. O modelo recebe somente catálogo semântico, escopo realmente disponível e candidatos necessários; nunca credenciais, metadados de conexão ou geometrias completas.
2. Solicite plano JSON estrito, com possibilidade de esclarecimento. Valide localmente e execute a semântica das etapas anteriores. Não presuma que JSON válido implica território, classe ou cálculo corretos.
3. Para saída inválida, permita no máximo uma tentativa de reparo com o erro de validação, sem fatos do gabarito de avaliação. Registre as tentativas, latência e tokens; não esconda falhas originais.
4. Suporte resolução de município/UF, classes, unidades, período e operação. Use candidatos e pergunta de esclarecimento para homônimos, termos vagos e denominador não definido. Preserve o contexto de esclarecimento sem herdar silenciosamente dados de outra sessão.
5. Encaminhe o plano ao motor determinístico. Publique os números do resultado e a frase quantitativa produzida pelo servidor. Se adicionar explicação livre, faça o modelo referenciar IDs de fatos e use um renderizador/validador; texto não verificado deve ser substituído pelo template, com fallback registrado.
6. Não atribua causas, ilegalidade, perda bruta ou qualidade temática dos mapas com base apenas em diferenças marginais de área. “Mudança observada na classificação” não é prova de mudança real específica no terreno.
7. Registre pergunta, plano candidato/executado, status, entidades, fontes, resultados e resposta final, com modelo, prompts e configurações. Não grave tokens OAuth2, Authorization, corpo de erros com segredos ou raciocínio interno do modelo.

Verifique perguntas válidas, ambiguidades, ano faltante, tentativa de induzir SQL livre, plano com campo inesperado, saída não JSON e explicação com número sem evidência. Faça um teste real pequeno no gateway se houver acesso; do contrário, identifique claramente o teste de contrato com mock. Ao concluir, uma consulta real deverá ser rastreável até seus dados, quando integrações reais estiverem disponíveis.
```

**Prompt 6 — API, CLI e demonstração reproduzível**

```text
Implemente a etapa 6: disponibilização local da solução por CLI e FastAPI.

1. Exponha consulta em português, retorno de esclarecimento e obtenção do resultado/evidências por identificador. A resposta deve distinguir estados e apresentar dados estruturados, texto, fontes, limitações e referências de execução.
2. Acrescente endpoints/CLI para capacidades: territórios/anos/classes/operações realmente materializados. Não anuncie anos apenas porque aparecem na configuração.
3. Crie exportação CSV/JSON e, se simples, visualização de tabela/gráfico dos valores já calculados. O gráfico não pode recalcular métricas com arredondamentos diferentes.
4. Não processe rasters no caminho de uma pergunta. Integrações bloqueantes não devem travar o event loop; use solução compatível com a escala local, sem adicionar filas/distribuição desnecessárias.
5. Implemente limites de tamanho, timeout, isolamento de sessões, logs redigidos e configuração de rede adequada a uma aplicação interna local. Não publicar na internet nem expor detalhes da conexão.
6. Prepare uma demonstração de escopo explícito: município, comparação 2015–2025, ranking dentro da UF piloto, homônimo/ambiguidade e dados indisponíveis. Só use valores reais calculados; resultados sintéticos precisam ser marcados como sintéticos.
7. Documente instalação, configuração local, diagnóstico, materialização e consulta, com caminhos relativos e sem credenciais. Uma UI web é opcional e só deve ser adicionada se não atrasar o experimento.

Critério de conclusão: comandos e endpoints exercitam o fluxo completo, exportações concordam com o resultado interno, capacidades refletem a cobertura e as evidências permitem reproduzir uma resposta. Não publicar/deployar a aplicação nesta etapa.
```

**Prompt 7 — benchmark, condições experimentais e comparação pareada**

```text
Implemente a etapa 7: avaliação científica da arquitetura, sem ajustar o sistema usando os resultados do teste.

1. Construa um benchmark versionado em português com case_id, family_id, pergunta, plano canônico, decisão esperada e resposta de referência. Proponha inicialmente 40 casos de desenvolvimento e 120 de teste, ajustáveis ao orçamento antes do congelamento. Inclua áreas, deltas, percentuais/pontos percentuais, rankings, conversões, homônimos, base zero, classes hierárquicas, dados faltantes e fora do escopo.
2. Gere gabaritos numéricos por caminho independente do executor de produção e confira invariantes/recortes conhecidos. A IA pode sugerir paráfrases, mas o mesmo modelo não pode ser o único validador da pergunta ou da resposta. Revise semanticamente uma amostra e casos ambíguos; registre essa revisão sem inventar avaliação humana que não ocorreu.
3. Separe famílias/paráfrases entre desenvolvimento e teste; evite vazamento territorial quando possível. Congele perguntas, gabaritos, tolerâncias e métricas por hashes antes de executar o teste. Não coloque respostas do teste nos exemplos do prompt.
4. Implemente A: documentação, sem dados numéricos; B: documentação + tabelas suficientes no contexto, sem ferramenta de cálculo; C: plano + executor + resposta verificada. Use o mesmo modelo e parâmetros compatíveis. A é diagnóstico de falta de evidências; C versus B é a comparação principal.
5. Para a tarefa principal, garanta que B receba todos os fatos necessários sem fornecer a resposta pronta nem truncar dados silenciosamente. Use a mesma política de esclarecimento e limites transparentes. Teste escalabilidade/contexto em experimento separado.
6. Defina acerto ponta a ponta por status, território, classe, anos, métrica, unidade, resultado e ranking. Registre erros técnicos no denominador principal, falhas JSON, falhas semânticas, cobertura, precisão das respostas emitidas, abstenção/esclarecimento, latência e tokens. Tolerâncias e regras para empates devem ser pré-definidas.
7. Salve saída individual por caso e condição: run_id, case_id, family_id, território, modelo, hashes/configuração, resposta final, plano, resultado, tentativas, tempos, tokens e escores. Dados de custo ausentes devem ficar null, sem estimar preço não conhecido.
8. Calcule a diferença pareada de acerto C−B. Use bootstrap pareado por famílias de consulta, preservando casos e condições de cada família, com 10.000 réplicas e seed registrada. Informe o número de grupos, casos e limitações de dependência territorial; faça sensibilidade por território se houver grupos suficientes. Não converter IC sobre acerto em IC da área ambiental.
9. Inclua verificação de repetibilidade em amostra limitada ou declare execução única. Não confundir temperature=0 com determinismo garantido. Se não houver orçamento/acesso para executar modelos reais, entregue o runner e relatórios de pendência, sem produzir métricas simuladas como resultados científicos.

Entregue benchmark, documentação do protocolo, resultados por caso, métricas agregadas e IC da diferença, se houver execuções reais. Execute primeiro um pequeno conjunto de desenvolvimento para verificar o pipeline, sem inspecionar o teste para melhorar prompts.
```

**Prompt 8 — consolidação e material para o artigo**

```text
Implemente a etapa 8: consolidação reproduzível e preparação do material científico.

1. Audite coerência entre cobertura geoespacial, snapshots, legenda, modelo, prompts e saídas de avaliação. Nenhuma condição pode usar outra revisão de dados sem identificação. Separe resultados reais, sintéticos e pendentes.
2. Gere tabelas e figuras por scripts a partir das saídas individuais: acerto ponta a ponta por condição/família, tipos de erro, cobertura e abstenção, latência/tokens e diferença pareada principal com IC. Não editar números manualmente na figura ou no texto.
3. Crie relatório em português com problema, fontes, método de área/limite, operações, arquitetura, baseline B, protocolo, resultados e limitações. A contribuição deve ser descrita como avaliação de uma arquitetura, sem alegar superioridade quando os dados não sustentarem.
4. Discuta recorte territorial/temporal, dependência entre casos, efeitos do benchmark por templates, escolhas semânticas, incerteza do produto MapBiomas, método de bordas/área, malha fixa, revisão do espelho e validade externa. Esclareça que o benchmark valida a resposta sobre dados de referência, não a verdade de campo dos mapas.
5. Verifique as normas atuais em https://proceedings.science/cfp/sbsr-2027?lang=pt-br e o template oficial. Na consulta de 19/10/2026, o prazo era 30/10/2026 e o limite era quatro páginas incluindo figuras, tabelas e referências; não assuma que permaneçam iguais sem conferir.
6. Prepare um rascunho no template e escolha o eixo principal compatível, provavelmente Geoinformática/Inteligência artificial, verificando os eixos atuais. Verifique bibliografia primária antes de citar; não invente DOI, regra do evento, autor ou resultado. Use marcadores explícitos onde faltar evidência.
7. Documente o uso de IA de acordo com a política efetivamente aplicável, sem atribuir regras não encontradas ao SBSR. Não incluir autores sem contribuição real.
8. Prepare uma lista de artefatos publicáveis com configuração sem segredos, códigos, recortes/estatísticas que possam ser redistribuídos, licença/atribuição, benchmark, respostas individuais e instruções de reprodução. Verifique credenciais, paths pessoais e metadados antes de propor publicação.

Não submeta, publique repositório nem faça deploy nesta etapa. Entregue material concreto para revisão autoral, com validações realizadas e limitações. Um artigo com resultados ainda não executados deve permanecer claramente identificado como rascunho incompleto.
```

**Como retomar entre etapas**

```text
Continue a implementação das consultas ambientais. Leia PLANEJAMENTO.md, docs/ESTADO_IMPLEMENTACAO.md e docs/DECISOES.md. Preserve o que já funciona e respeite os testes e contratos existentes. Vou enviar abaixo o prompt da próxima etapa. Use as credenciais locais já configuradas sem imprimi-las; não solicite novamente informações que estejam disponíveis no ambiente.
```

Se a integração real ficar bloqueada, conclua primeiro os contratos, testes geoespaciais pequenos, executor e benchmark sintético de infraestrutura. A execução científica real continua pendente até que dados e SerproLLM sejam acessíveis; testes simulados não substituem essa execução.
