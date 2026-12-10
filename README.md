# LeafVision — Robot Perception

Prova de conceito de classificação do estado de folhas para o trabalho de Robot Perception do PPGMC/FURG. A aplicação usa FastAPI, templates Jinja2 e MobileNetV3 Small com transferência de aprendizado. As telas permitem treinar, acompanhar a execução, consultar métricas e enviar uma imagem para análise.

## 1. Preparar o ambiente

Use Python 3.12. Execute os comandos na raiz do projeto:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

A instalação acima usa CPU e dispensa placa de vídeo. A implementação executa o modelo em CPU. O primeiro treinamento precisa de acesso à internet para baixar os pesos do ImageNet, com cerca de 10 MB, salvos por padrão em `data/torch/hub`. Para escolher outro diretório de cache:

```bash
export TORCH_HOME="$PWD/data/torch"
```

Com o ambiente ativado, baixe as imagens e depois inicie a aplicação, sempre na raiz do projeto:

```bash
python download_dataset.py --limit 500 --workers 8
uvicorn main:app --host 0.0.0.0 --port 8000 --reload --no-access-log
```

O script salva as imagens em `data/dataset/` e os metadados da coleta em `data/dataset_inventory.json` e `data/dataset_source.json`. A segunda execução verifica e reaproveita os arquivos existentes.

## 2. Preparar as imagens

Você pode usar imagens próprias, organizando uma pasta por classe:

```text
data/dataset/
├── Tomate - Saudável/
│   ├── folha_01.jpg
│   └── folha_02.jpg
├── Tomate - Pinta-preta/
│   ├── folha_01.jpg
│   └── folha_02.jpg
├── Batata - Requeima/
│   ├── folha_01.jpg
│   └── folha_02.jpg
└── Pimentão - Mancha bacteriana/
    ├── folha_01.jpg
    └── folha_02.jpg
```

Use nomes legíveis de planta e condição nas pastas. A aplicação também traduz os rótulos originais das classes cadastradas do PlantVillage, por exemplo, `Tomato___Early_blight` aparece como **Tomate - Pinta-preta** nas telas, na API, nas métricas e nos resultados de modelos antigos. As imagens devem ficar diretamente dentro das pastas, nos formatos JPEG, PNG ou WebP. Há um mínimo técnico de cinco imagens distintas por classe e duas classes; prefira pelo menos 100 imagens por classe para iniciar um experimento. O mínimo técnico serve apenas para verificar o funcionamento.

O catálogo inclui **38 classes de folhas de 14 culturas**. Os nomes exibidos são em português:

| Planta | Condições na base |
| --- | --- |
| Tomate | Saudável, pinta-preta, requeima, mancha bacteriana, mancha de cladospório, septoriose, ácaro-rajado, mancha-alvo, vírus do mosaico e vírus do enrolamento amarelo das folhas |
| Batata | Saudável, pinta-preta e requeima |
| Pimentão | Saudável e mancha bacteriana |
| Maçã | Saudável, sarna, podridão negra e ferrugem do cedro e da macieira |
| Mirtilo | Saudável |
| Cereja | Saudável e oídio |
| Milho | Saudável, cercosporiose, ferrugem comum e helmintosporiose |
| Uva | Saudável, podridão negra, esca e mancha de isariopsis |
| Laranja | Greening (HLB) |
| Pêssego | Saudável e mancha bacteriana |
| Framboesa | Saudável |
| Soja | Saudável |
| Abóbora | Oídio |
| Morango | Saudável e queima das folhas |

A base contém fotos de **folhas**, incluindo folhas saudáveis e folhas com doenças ou sintomas de pragas. Algumas culturas têm apenas uma condição representada. Por exemplo, a base não inclui laranja saudável; o modelo não consegue avaliar condições ausentes do treinamento.

Para fazer uma coleta grande:

```bash
python download_dataset.py --limit 500 --workers 8
```

O alvo é de 500 imagens por classe. Quando uma classe tiver menos imagens, todas as disponíveis serão coletadas. Para baixar todas as imagens disponíveis:

```bash
python download_dataset.py --all --workers 8
```

Para baixar apenas algumas plantas ou fazer um ensaio menor:

```bash
python download_dataset.py --plants batata pimentao --limit 30
```

As opções de plantas são `tomate`, `batata`, `pimentao`, `maca`, `mirtilo`, `cereja`, `milho`, `uva`, `laranja`, `pessego`, `framboesa`, `soja`, `abobora` e `morango`. O filtro escolhe o que será coletado; o treinamento usa todas as classes presentes em `data/dataset`.

O coletor usa o [repositório do PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), fixa uma revisão e consulta o inventário de cada classe sem o limite de mil arquivos da listagem comum do GitHub. A API pública tem limites de requisições; o inventário é salvo para evitar consultas repetidas nas retomadas. Há até três tentativas em falhas transitórias de rede, e `--workers` controla de 1 a 16 downloads simultâneos.

Arquivos de controle da coleta, separados dos logs de terminal:

- `data/dataset_inventory.json`: revisão da fonte, arquivos e checksums esperados por classe.
- `data/dataset_source.json`: origem, nomes em português, quantidades, estado da coleta, falhas e checksums SHA-256 dos arquivos concluídos.

A origem é atualizada durante a coleta. Se houver falha ou interrupção, execute o mesmo comando: arquivos existentes são validados e reaproveitados, arquivos corrompidos são substituídos, e arquivos faltantes são baixados. O terminal informa o andamento a cada 100 arquivos e no fim de cada classe. Os arquivos de controle são metadados da base; os logs continuam somente no terminal.

O coletor preserva as imagens existentes. O limite indica o alvo da seleção de cada classe e não remove arquivos quando você reduz o valor. Use outro `--output` para montar uma base independente. Novas pastas recebem nomes em português; as pastas antigas são reaproveitadas para preservar os registros anteriores.

Cada pasta de saída tem seus próprios arquivos de controle: `--output data/experimento` usa `data/experimento_inventory.json` e `data/experimento_source.json`. Isso permite manter bases lado a lado sem misturar os registros. As imagens existentes também são decodificadas antes de serem reaproveitadas; arquivos inválidos são baixados novamente mesmo em inventários antigos sem checksum. Uma falha na retomada remove o registro anterior de sucesso daquele arquivo e fica indicada no manifesto.

Espere a coleta terminar antes de iniciar um treinamento. Depois de adicionar plantas ou condições, faça um novo treinamento para que o modelo aprenda as novas classes. O modelo ativo anterior continua disponível e reconhece apenas as classes com que foi treinado. A tradução dos nomes aparece imediatamente, inclusive nos modelos antigos.

O catálogo de nomes fica em `app/core/plant_classes.py`. Imagens próprias também podem usar outras plantas, em pastas como `Manjericão - Saudável`.

Para manter fotos da mesma folha juntas, crie `data/dataset/leaf_groups.json`, mapeando cada caminho relativo para um identificador da folha de origem:

```json
{
  "Tomate - Saudável/folha_01.jpg": "tomate-folha-001",
  "Tomate - Saudável/folha_01_outro_angulo.jpg": "tomate-folha-001",
  "Tomate - Saudável/folha_02.jpg": "tomate-folha-002"
}
```

O exemplo é parcial: o arquivo real precisa listar todas as imagens da base, com pelo menos cinco folhas de origem distintas por classe. Use identificadores únicos na base inteira e repita o mesmo identificador em todas as fotos da mesma folha, inclusive se houver rótulos diferentes. A divisão usa cinco grupos de aproximadamente 20% das amostras: três para treino, um para validação e um para teste, buscando preservar a distribuição das classes. Grupos inteiros permanecem juntos, então as proporções podem variar. Metadados incompletos, duplicatas com origens conflitantes ou classes ausentes em uma divisão impedem o treinamento.

O coletor atual não importa identificadores de folhas do PlantVillage. Sem `leaf_groups.json`, a aplicação mantém a divisão por imagem e avisa dessa limitação na tela de treinamento. Para usar a divisão por origem, registre os identificadores conhecidos e faça um novo treinamento. O campo `split_strategy` do treinamento e o campo `leaf_group` de cada amostra em `split.json` registram a estratégia e as origens usadas.

A coleta ampliada realizada neste ambiente reuniu **17.910 imagens de folhas**, distribuídas entre as 38 classes das 14 culturas, sem falhas de download. A validação encontrou uma duplicata idêntica e nenhuma imagem inválida ou conflito de rótulos. Com semente 42, a preparação para treinamento resulta em 17.909 imagens distintas: 10.751 para treino, 3.579 para validação e 3.579 para teste. O relatório dessa verificação está em `data/dataset_quality.json`. Essa verificação não identifica imagens apenas parecidas ou fotos diferentes da mesma folha.

Para guardar os dados em outro lugar, defina `LEAFVISION_DATA_DIR` antes de baixar a base e iniciar o servidor:

```bash
export LEAFVISION_DATA_DIR="$PWD/dados-experimento"
```

## 3. Iniciar a aplicação

```bash
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload --no-access-log
```

Abra [http://127.0.0.1:8000](http://127.0.0.1:8000).

- `/`: upload e análise de uma folha.
- `/treinamentos`: imagens disponíveis, formulário de treinamento e histórico.
- `/treinamentos/{id}`: andamento, métricas e matriz de confusão.
- `/docs`: documentação interativa da API.

O parâmetro `--reload` reinicia o servidor quando o código é alterado. Durante um treinamento, evite editar os arquivos de código para não provocar uma reinicialização. Use **um único processo**, sem `--workers`, pois a fila de execução é local ao processo. Ao encerrar normalmente, o servidor espera o treinamento terminar; se for encerrado à força, a execução pendente será marcada como interrompida na próxima inicialização.

## 4. Treinar pela tela

1. Entre em **Treinamentos** e confira as classes e quantidades.
2. Comece com 10 épocas, lote 16, taxa de aprendizado 0,001 e semente 42.
3. Clique em **Iniciar treinamento**.
4. Acompanhe a página da execução, que atualiza a cada cinco segundos.
5. Ao concluir, consulte a acurácia no teste, a matriz de confusão e as métricas por classe.

O treinamento acontece em uma thread separada. Uma segunda solicitação recebe HTTP 409 enquanto já houver treinamento em andamento. O tempo depende do número de imagens e da CPU. Uma execução concluída normalmente se torna o modelo ativo. Se o modelo ativo foi ajustado e avaliado com PlantDoc, ele é preservado ao treinar pela tela. Uma falha preserva o modelo anterior.

O fluxo aplicado é:

1. Validar as imagens e remover duplicatas pelo conteúdo dos pixels decodificados. Imagens idênticas com rótulos diferentes interrompem a preparação.
2. Separar em aproximadamente 60% treino, 20% validação e 20% teste, com semente fixa. Quando `leaf_groups.json` estiver presente, manter todas as fotos da mesma folha na mesma divisão. O tamanho dos grupos e o arredondamento podem alterar as proporções.
3. Redimensionar para 224 × 224 pixels e normalizar com as médias e desvios do ImageNet. Somente no treino, aplicar inversão horizontal aleatória e rotação de até 15 graus.
4. Carregar MobileNetV3 Small com pesos do ImageNet, congelar os parâmetros existentes e treinar apenas a última camada linear para as classes locais.
5. Selecionar a melhor época pela acurácia na validação.
6. Avaliar uma vez no conjunto de teste, separado das etapas anteriores, e salvar o modelo e as métricas.

A loss usa entropia cruzada e o otimizador é Adam. A matriz mostra classes reais nas linhas e previstas nas colunas. Precisão mede a proporção de previsões corretas entre as previsões de uma classe; recall mede quantas imagens daquela classe foram reconhecidas; F1 combina as duas medidas.

Arquivos gerados por execução:

```text
data/runs/<id>/
├── status.json
├── split.json
└── model.pt
```

`status.json` guarda configuração, histórico e avaliação. `split.json` registra os arquivos de cada partição. `model.pt` contém pesos e classes. `data/active_model.json` aponta para a execução ativa. Esses arquivos persistem depois de reiniciar o servidor. Bases, caches e modelos ficam fora do versionamento.

Registros de treinamento ilegíveis são preservados em disco, ignorados no histórico e indicados nos logs. Se a referência ao modelo ativo estiver inválida ou apontar para um registro ausente, a aplicação permite preparar um novo modelo. Se o checkpoint estiver ausente, corrompido ou produzir valores numéricos inválidos, a análise retorna HTTP 503 com orientação para restaurar o checkpoint ou treinar novamente, sem emitir uma classificação.

## 5. Analisar uma imagem

1. Depois de treinar, abra **Analisar folha**.
2. Selecione uma foto JPEG, PNG ou WebP de até 10 MB e 20 milhões de pixels.
3. Clique em **Analisar imagem**.
4. Consulte a classe prevista, a confiança, as probabilidades de todas as classes e o mapa Grad-CAM.

A imagem é processada em memória, sem guardar o upload em disco. O mapa Grad-CAM usa gradientes da classe prevista na última saída convolucional. As regiões com ativação positiva aparecem sobre a imagem redimensionada. Esse mapa é uma explicação aproximada do comportamento do modelo; não é uma segmentação da doença. Caso não haja ativação positiva, a tela informa essa limitação.

Quando a classe prevista é saudável e a confiança atinge 70%, a tela indica essa previsão e a API retorna `is_healthy: true`. Abaixo de 70%, o resultado é inconclusivo: a API retorna `status: "inconclusive"`, `class_name: null` e `is_healthy: null`, sem afirmar saúde ou doença. `candidate_class` preserva a hipótese mais provável para interpretar as probabilidades e o Grad-CAM. A confiança exibida vem do softmax. O treinamento com PlantDoc ajusta uma temperatura na validação, aplicada também na inferência. Checkpoints anteriores usam o valor padrão de 1, sem calibração. Uma imagem de outra espécie, um fundo diferente ou até uma imagem sem folha ainda pode receber uma classe conhecida com confiança alta. A regra de confiança não substitui um detector de folhas ou de imagens fora da base.

O modelo é carregado na primeira análise e reaproveitado em memória por processo. Quando o modelo ativo muda ou seu arquivo é substituído, o próximo pedido recarrega o cache. Os cálculos de cada análise, incluindo Grad-CAM, usam tensores próprios.

## 6. Usar a API

Exemplos com o servidor em execução:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/dataset

curl -X POST http://127.0.0.1:8000/api/trainings \
  -H 'Content-Type: application/json' \
  -d '{"epochs":10,"batch_size":16,"learning_rate":0.001,"seed":42}'
```

Copie o `id` retornado para consultar a execução:

```bash
curl http://127.0.0.1:8000/api/trainings/ID_DO_TREINAMENTO
curl http://127.0.0.1:8000/api/trainings
curl http://127.0.0.1:8000/api/model

curl -X POST http://127.0.0.1:8000/api/predictions \
  -F 'file=@/caminho/para/folha.jpg'
```

| Método | Rota | Resultado |
| --- | --- | --- |
| GET | `/health` | Estado da aplicação |
| GET | `/api/dataset` | Classes e quantidades de arquivos |
| POST | `/api/trainings` | Inicia treinamento e retorna HTTP 202 com o ID |
| GET | `/api/trainings` | Histórico de treinamentos |
| GET | `/api/trainings/{id}` | Estado, histórico e métricas de uma execução |
| GET | `/api/model` | Informações do modelo ativo; HTTP 404 se não houver |
| POST | `/api/predictions` | Upload multipart em `file`, com `mode` opcional (`auto` ou `leaf`) |

A análise retorna `status` (`classified` ou `inconclusive`), `class_name` (nulo quando inconclusivo), `candidate_class`, `confidence` entre 0 e 1, `is_healthy` (nulo quando inconclusivo), `low_confidence`, `model_id`, `probabilities`, `original_image`, `activation_image`, `activation_available` e `notice`. As duas imagens são URLs de dados JPEG em base64. Resultados inconclusivos também retornam HTTP 200. Clientes da API devem verificar `status` antes de usar a classe. A API responde HTTP 409 se não houver modelo ativo válido nos metadados, 413 para upload acima de 10 MB, 422 para imagem ou parâmetros inválidos e 503 se o checkpoint ativo não puder ser usado.

`image_kind` vale `leaf`; a análise é destinada a imagens de folhas.

## 7. Acompanhar os logs

Os logs da aplicação aparecem apenas no terminal em que o Uvicorn está sendo executado. A aplicação não cria arquivos nem pastas de logs.

Em `DEBUG`, cada requisição registra método, rota, status HTTP e duração em milissegundos. No nível padrão `INFO`, acessos normais, arquivos estáticos, respostas 304 e renderização de telas não geram esses detalhes; respostas 4xx e 5xx continuam registradas como avisos ou erros. O campo `request_id` relaciona os eventos da mesma requisição e também é enviado no cabeçalho `X-Request-ID` da resposta. Os logs do treinamento em segundo plano mantêm o identificador da requisição que o iniciou e incluem o ID da execução.

Em `INFO`, os registros mostram recebimento e validação das imagens e resultado da classificação. Detalhes de telas e consultas ficam em `DEBUG`. No treinamento, mostram preparação da base, conclusão de cada época com loss e acurácia na validação, avaliação no teste e ativação do modelo. Erros inesperados incluem o traceback.

Use `--no-access-log` para desativar a linha de acesso independente do Uvicorn e evitar registros duplicados. `200 OK` significa requisição atendida e `304 Not Modified` indica reutilização do cache do navegador; ambos são comportamentos normais.

Para investigar os acessos detalhadamente:

```bash
LEAFVISION_LOG_LEVEL=DEBUG uvicorn main:app --host 0.0.0.0 --port 8000 --reload --no-access-log
```

O nível padrão é `INFO`. Para exibir apenas avisos e erros da aplicação e do Uvicorn:

```bash
LEAFVISION_LOG_LEVEL=WARNING uvicorn main:app --host 0.0.0.0 --port 8000 --reload --no-access-log --log-level warning
```

## 8. Executar os testes

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Os testes verificam as telas, validação de arquivos e parâmetros, separação das amostras, treinamento, persistência, inferência com Grad-CAM e tratamento de falhas. Usam imagens sintéticas e a mesma arquitetura com pesos aleatórios para funcionar sem baixar pesos ou datasets. Eles verificam o funcionamento da aplicação; não medem a qualidade científica do modelo.

Para reavaliar todos os modelos locais concluídos com as imagens de teste salvas em cada execução:

```bash
python evaluate_models.py
```

O comando requer os arquivos `model.pt`, `status.json`, `split.json` e as imagens originais em `data/dataset`. Para outro diretório de dados, use `python evaluate_models.py --data-dir /caminho/para/dados`. A avaliação usa CPU, não treina novamente e não altera o modelo ativo. Salva ou substitui o relatório em `data/model_evaluation.json`, com acurácia geral, métricas por classe, matriz de confusão, quantidade de resultados inconclusivos, acurácia entre as classificações aceitas e erros entre folhas saudáveis e doentes.

A avaliação verifica imagens válidas, arquivos e pixels idênticos entre divisões e grupos de origem quando registrados em `split.json`. Também executa o fluxo completo com Grad-CAM em uma imagem de teste por classe e faz três sondagens sintéticas sem folha (branco, preto e ruído). Essas sondagens não demonstram detecção geral de imagens sem folha. Sem identificadores de origem, fotos diferentes da mesma folha ainda podem aparecer em divisões distintas.

## Treinamento para fotos de folhas fora do PlantVillage

O script `train_robust_model.py` usa a divisão salva de um treinamento original de 38 classes, mantém as fotos de teste do PlantVillage e remove de treino e validação as origens que colidem com divisões de prioridade maior. Ele usa o mapa de folhas do PlantVillage para os arquivos com origem conhecida. Também combina a base com fotos do [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset), usa a separação oficial para o teste externo e remove duplicatas exatas e imagens com impressão visual muito semelhante. O conjunto externo contém apenas classes com equivalência no catálogo.

O ajuste fino inicializa a MobileNetV3 Small com pesos do ImageNet, libera os últimos cinco blocos convolucionais e o classificador, aplica variação de enquadramento e cor e dá mais peso às fotos do PlantDoc no treinamento. A melhor época é escolhida pelo F1 macro na validação dos dois conjuntos, e a confiança é ajustada com dados de validação. O teste é usado depois para comparar o candidato com o modelo original.

```bash
python train_robust_model.py --baseline ID_DO_TREINO_ORIGINAL --download-sources --epochs 6
python train_robust_model.py --activate ID_DO_CANDIDATO_APROVADO
```

Para comparar a variante MobileNetV3 Large a 320 × 320 com um modelo já treinado com PlantDoc, use a execução ativa como referência. O script reaproveita as partições salvas e mede cada checkpoint na sua própria resolução. Neste exemplo, as três primeiras épocas usam 224 × 224 e as três finais usam 320 × 320. A escolha do checkpoint considera apenas as épocas treinadas na resolução final.

```bash
python train_robust_model.py --baseline ID_DO_MODELO_COM_PLANTDOC \
  --architecture mobilenet_v3_large --input-size 320 --warmup-epochs 3 --epochs 6 --threads 6
```

O primeiro uso da MobileNetV3 Large baixa os pesos do ImageNet, com cerca de 21 MB. A arquitetura e a resolução são gravadas no checkpoint. Na análise de folhas, a API expõe a resolução em `input_size`, e o Grad-CAM é gerado nesse mesmo tamanho. Checkpoints antigos continuam usando 224 × 224.

O download do PlantDoc usa aproximadamente 1 GB. O script salva as imagens preparadas em `data/dataset/.plantdoc` e a comparação em `data/runs/<id>/comparison.json`. O segundo comando ativa o checkpoint escolhido e também pode ser usado para voltar a uma execução anterior. O treinamento pela tela continua sendo o fluxo para bases locais organizadas por classe.

Nesta comparação local, o candidato foi ativado pelo ganho nas fotos externas:

| Teste | Fotos | Modelo anterior | Modelo ajustado |
| --- | ---: | ---: | ---: |
| PlantVillage | 3.579 | 95,8% | 90,6% |
| PlantDoc | 235 | 23,8% | 58,3% |
| PlantDoc, folhas de macieira | 29 | 10,3% | 58,6% |

As métricas da tabela usam a hipótese mais provável antes da regra de abstenção. No PlantDoc, com o limiar de 70%, o candidato respondeu conclusivamente a 112 de 235 imagens e acertou 88 dessas 112 previsões. O subconjunto de folhas de macieira tem só 29 fotos.

O modelo ativo neste ambiente é a MobileNetV3 Large a 320 × 320, escolhida após a comparação com a Small ajustada a 224 × 224. As duas variantes foram medidas nas mesmas partições de teste.

| Teste | Fotos | Small, 224 px | Large, 320 px |
| --- | ---: | ---: | ---: |
| PlantVillage | 3.579 | 90,6% | 93,2% |
| PlantDoc | 235 | 58,3% | 66,8% |
| PlantDoc, folhas de macieira | 29 | 58,6% | 79,3% |

Os valores acima consideram a hipótese mais provável antes da abstenção. No PlantDoc, a Large deu 140 respostas conclusivas e acertou 112 delas. A Small deu 112 e acertou 88. A comparação completa está em `data/runs/9a07b4d42ef84659a92ce09e3d01d81a/comparison.json`.

## Organização

```text
main.py
download_dataset.py
app/
├── __init__.py
├── app.py
├── settings.py
├── api/
│   ├── routes.py
│   ├── training/
│   │   ├── controller.py
│   │   ├── schemas.py
│   │   └── services/
│   ├── prediction/
│   │   ├── controller.py
│   │   └── services/
│   └── system/controller.py
├── core/
│   ├── images.py
│   ├── model.py
│   ├── plant_classes.py
│   ├── storage.py
│   └── plantvillage_dataset.py
└── views/
    ├── controller.py
    ├── templates/
    └── static/style.css
tests/
data/
```

A estrutura segue o padrão de factory `create_app`, registro central de rotas e separação entre controllers e services do projeto de referência. As páginas são renderizadas pelo próprio FastAPI, sem frontend separado.

## Apresentação do trabalho e limitações

Neste ambiente, a base ampliada do PlantVillage foi usada para treinar um modelo com 38 classes de 14 culturas, incluindo 12 classes de folhas saudáveis. Foram usadas 17.909 imagens distintas, semente 42, três épocas, lote 16 e taxa de aprendizado 0,001. A melhor acurácia na validação foi 95,22%, e a acurácia no teste interno foi 94,80% em 3.579 imagens. O modelo ativo está em `data/`, ignorado pelo Git. Os resultados aparecem com os nomes das plantas e condições em português. A acurácia interna não constitui validação para uso em campo.

Para a entrega, registre a quantidade de imagens, as classes, a semente, os parâmetros e as métricas. Separe também fotos externas ao PlantVillage e apresente exemplos de acertos e erros. A acurácia obtida no teste interno não estima, sozinha, o desempenho em campo.

A remoção de duplicatas detecta pixels idênticos, mas não identifica fotos parecidas ou folhas fotografadas várias vezes. Quando houver identificação da planta ou folha de origem, faça uma separação por origem antes de comparar resultados científicos. O conjunto de teste não deve orientar ajustes repetidos de hiperparâmetros.

Este projeto é uma demonstração acadêmica local, sem autenticação ou fila distribuída. A classificação não substitui avaliação agronômica. Não há modelo com qualidade validada incluído no código; a qualidade depende da base e da avaliação experimental.

Referências: [PlantVillage e condições de uso da base](https://github.com/spMohanty/PlantVillage-Dataset), [MobileNetV3 Small no Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html), [Grad-CAM](https://arxiv.org/abs/1610.02391), [doenças da batata — Embrapa](https://www.embrapa.br/en/web/hortalicas/batata/doencas) e [mancha bacteriana em pimentão e tomate — APS](https://www.apsnet.org/edcenter/pdlessons/Pages/BacterialSpotPort.aspx).
