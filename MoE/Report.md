# Report

## BART
"rouge1": 0.4406701519330214,
"rouge2": 0.2064079445997225,
"rougeL": 0.3596999420658522,
"rougeLsum": 0.3597303673787874,
"bleu": 0.1400075177434413,
"bertscore_P": 0.5260201096534729,
"bertscore_R": 0.46650779247283936,
"bertscore_F1": 0.4963165521621704,
"compression_ratio": 0.09065203920196403,
"extractiveness": 0.7277191633378812
"summaC": "0.242980"

## T5-base finetuned
https://huggingface.co/kuttyappan/moe_models/blob/main/t5_finetuned.ckpt
"rouge1": 0.3460428678158316,
"rouge2": 0.11513571405800174,
"rougeL": 0.26849046069846355,
"rougeLsum": 0.2685644033355616,
"bleu": 0.06626213693737955,
"bertscore_P": 0.4238417446613312,
"bertscore_R": 0.3482182025909424,
"bertscore_F1": 0.38611823320388794,
"compression_ratio": 0.08704676682997559,
"extractiveness": 0.784638830693934,
"summaC": "0.246098" 

## Llama 3.2 1B instruction tuned
https://huggingface.co/kuttyappan/moe_models/blob/main/llama.safetensors
"rouge1": 0.3608036391618413,
"rouge2": 0.13096794645911453,
"rougeL": 0.28488303456257913,
"rougeLsum": 0.2849281718914973,
"bleu": 0.07838850129370682,
"bertscore_P": 0.42186638712882996,
"bertscore_R": 0.37483206391334534,
"bertscore_F1": 0.3985532522201538,
"compression_ratio": 0.09308050027346533,
"extractiveness": 0.6912448341593979,
"summaC": 0.239290

## TopK with Load Balancing Loss
https://huggingface.co/kuttyappan/moe_models/blob/main/moe_topk.ckpt

"rouge1": 0.13847404781103972,
"rouge2": 0.027501140121380017,
"rougeL": 0.11748428781393945,
"rougeLsum": 0.11767162428412939,
"bleu": 0.012845108831079016,
"bertscore_P": -0.31639546155929565,
"bertscore_R": -0.021386059001088142,
"bertscore_F1": -0.1768551468849182,
"compression_ratio": 0.11348090019938599,
"extractiveness": 0.7691465521855906
"summaC": 0.337129


## TopK without Load Balancing Loss
https://huggingface.co/kuttyappan/moe_models/blob/main/moe_topk_nobalancer.ckpt
"rouge1": 0.17691951107108866,
"rouge2": 0.03699625896482298,
"rougeL": 0.14707852561261445,
"rougeLsum": 0.14661073890594079,
"bleu": 0.02022533072629342,
"bertscore_P": -0.06009818986058235,
"bertscore_R": 0.0373510979115963,
"bertscore_F1": -0.013758054003119469,
"compression_ratio": 0.09048138455152593,
"extractiveness": 0.7190855221157836
"summaC": 0.318570

## Hash with Load Balancing Loss
https://huggingface.co/kuttyappan/moe_models/blob/main/moe_hash.ckpt
"rouge1": 0.1567040449110488,
"rouge2": 0.024508300830425198,
"rougeL": 0.1329770066495119,
"rougeLsum": 0.13300645951719575,
"bleu": 0.010358845330494993,
"bertscore_P": -0.1718950867652893,
"bertscore_R": -0.018568741157650948,
"bertscore_F1": -0.09820868819952011,
"compression_ratio": 0.09645066281571621,
"extractiveness": 0.7224382449009864
"summaC": 0.310168


## Hash without Load Balancing Loss
https://huggingface.co/kuttyappan/moe_models/blob/main/moe_hash_nobalancer.ckpt
"rouge1": 0.14858106198770277,
"rouge2": 0.024720649597882977,
"rougeL": 0.12466043227360467,
"rougeLsum": 0.12455045435713503,
"bleu": 0.01198250291302436,
"bertscore_P": -0.192441925406456,
"bertscore_R": -0.012870671227574348,
"bertscore_F1": -0.10648287832736969,
"compression_ratio": 0.09476069917367061,
"extractiveness": 0.7176547725535017
"summaC": 0.315022

Look at the plots we can see that the load balancer loss prevents the fraction of tokens to dying out to only two experts. With the loss we see somewhat close to equal splits while with no loss we see that we end up havin two experts go extinct 



"document": "Prison Link Cymru had 1,099 referrals in 2015-16 and said some ex-offenders were living rough for up to a year before finding suitable accommodation.\nWorkers at the charity claim investment in housing would be cheaper than jailing homeless repeat offenders.\nThe Welsh Government said more people than ever were getting help to address housing problems.\nChanges to the Housing Act in Wales, introduced in 2015, removed the right for prison leavers to be given priority for accommodation.\nPrison Link Cymru, which helps people find accommodation after their release, said things were generally good for women because issues such as children or domestic violence were now considered.\nHowever, the same could not be said for men, the charity said, because issues which often affect them, such as post traumatic stress disorder or drug dependency, were often viewed as less of a priority.\nAndrew Stevens, who works in Welsh prisons trying to secure housing for prison leavers, said the need for accommodation was \"chronic\".\n\"There's a desperate need for it, finding suitable accommodation for those leaving prison there is just a lack of it everywhere,\" he said.\n\"It could take six months to a year, without a lot of help they could be on the streets for six months.\n\"When you think of the consequences of either being on the street, especially with the cold weather at the moment or you may have a roof over your head, sometimes there is only one choice.\"\nMr Stevens believes building more one-bedroom flats could help ease the problem.\n\"The average price is a hundred pounds a week to keep someone in a rented flat, prison is a lot more than that so I would imagine it would save the public purse quite a few pounds,\" he said.\nOfficial figures show 830 one-bedroom properties were built in the year to March 2016, of an overall total of 6,900 new properties in Wales.\nMarc, 50, who has been in and out of prison for the past 20 years for burglary offences, said he struggled to find accommodation each time he was released.\nHe said he would ask himself: \"Where am I going to stay? Where am I going to live? Have I got somewhere where I can see my daughter.\"\n\"You're put out among the same sort of people doing the same sort of thing, and it's difficult, it's difficult to get away from it. It's like every man for himself, there's nothing.\"\nMarc has now found stable accommodation with homeless charity Emmaus and said it had been life changing.\n\"You feel safe, you got hot food, you've got company of people in similar situations to yourself but all dealing with different issues. It's a constructive, helpful atmosphere,\" he said.\nTom Clarke, chief executive of Emmaus South Wales, agreed there was not enough support available.\n\"We do still see [people] homeless on the streets, so clearly they haven't got accommodation and haven't got provision,\" he said.\n\"I think the key is connecting people with the services they need. I don't delude myself that Emmaus can offer a one size fits all for everyone, we can't.\n\"But there must be other opportunities and given suitable encouragement I believe that can and should happen.\"\nA Welsh Government spokesman said the national pathway for homeless services to children, young people and adults in the secure estate had prevented many people from losing their home whilst serving their prison sentence.\nIt added there were already significant demands for one-bedroom flats across the public and private sector and it was providing 20,000 new affordable homes in the next five years.",
"reference": "There is a \"chronic\" need for more housing for prison leavers in Wales, according to a charity.", 

BART: "prediction": "The number of people referred to a charity for help finding housing after being released from prison has risen by more than a third in a year."
Relevance: Not a summary but relevant
Coherence: extremely coherent
Fluency: no grammar errors
Facts: no false claims

T5: A charity has said it is \"disappointed\" that a lack of housing is preventing people from finding housing
Relevance: Not a summary but relevant
Coherence: Doesn't make sense at the end
Fluency: no grammar errors
Facts: no false claims

LLAMA: A homeless man has said he is \"furious\" that there is not enough accommodation available for those who have been released from prison
Relevance: Not a summary but relevant
Coherence: Makes sense
Fluency: no grammar errors
Facts: no false claims

TOPK: a \"fright\" a a a a a a a a a a a a a a a a a a a a a a a a a a a a
Relevance: None
Coherence: zero
Fluency: none
Facts: no claims

TOPK_NOBALANCE:prison in Wales are being urged to help a report into a prison for the first time in Wales.
Relevance: some related words
Coherence: zero
Fluency: very little
Facts: nonsensical claims

HASH, a new \"ad\" in the UK's UK's a \"a report\" by a a new report
Relevance: None
Coherence: zero
Fluency: none
Facts: no sense to establish 

HASH_NOBALANCE Hundreds of people have been killed in the UK's UK in the UK's - a \"re-year-old girl\" - a \"sa a - a a \"sa \"sex-year-old girl\" in the UK.
Relevance: None
Coherence: zero
Fluency: none
Facts: no sense to establish 


"document": "Officers searched properties in the Waterfront Park and Colonsay View areas of the city on Wednesday.\nDetectives said three firearms, ammunition and a five-figure sum of money were recovered.\nA 26-year-old man who was arrested and charged appeared at Edinburgh Sheriff Court on Thursday.",
"reference": "A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh."

BART: "prediction": "A man has been charged in connection with a firearms and ammunition operation in Edinburgh."
Relevance: Good
Coherence: Great
Fluency: completely fluent
Facts: No actual info about being connected was made

T5: Police in Edinburgh have arrested a man after he was spotted with a gun.
Relevance: Okay
Coherence: Great
Fluency: completely fluent
Facts: He was not spotted with a gun. they searched his place 

LLAMA: A man has been charged with firearms offences after police carried out a search in Edinburgh
Relevance: great
Coherence: Great
Fluency: completely fluent
Facts: They searched his house. not edinburgh 

TOPK: Hundreds of a man has been charged with a man in a house in a house in a house in a house in a house.
Relevance: None
Coherence: None
Fluency: little
Facts: None 

TOPK_NOBALANCE: Hundreds of a man has been charged with a man in Edinburgh.
Relevance: None
Coherence: None
Fluency: little
Facts: None 

HASH: "man has died after a man was arrested in court charged with a stabbed in a stabbed in a stabbed.
Relevance: None
Coherence: None
Fluency: little
Facts: None 

HASH_NOBALANCE man arrested on suspicion of murdering a house in connection with a street in a stabbed to a street.
Relevance: little
Coherence: None
Fluency: little
Facts: None 

"Jordan Hill, Brittany Covington and Tesfaye Cooper, all 18, and Tanishia Covington, 24, appeared in a Chicago court on Friday.\nThe four have been charged with hate crimes and aggravated kidnapping and battery, among other things.\nAn online fundraiser for their victim has collected $51,000 (Â£42,500) so far.\nDenying the four suspects bail, Judge Maria Kuriakos Ciesil asked: \"Where was your sense of decency?\"\nProsecutors told the court the beating started in a van and continued at a house, where the suspects allegedly forced the 18-year-old white victim, who suffers from schizophrenia and attention deficit disorder, to drink toilet water and kiss the floor.\nPolice allege the van was earlier stolen by Mr Hill, who is also accused of demanding $300 from the victim's mother while they held him captive, according to the Chicago Tribune.\nThe court was also told the suspects stuffed a sock into his mouth, taped his mouth shut and bound his hands with a belt.\nIn a video made for Facebook Live which was watched millions of times, the assailants can be heard making derogatory statements against white people and Donald Trump.\nThe victim had been dropped off at a McDonalds to meet Mr Hill - who was one of his friends - on 31 December.\nHe was found by a police officer on Tuesday, 3 January, a day after he was reported missing by his parents.\nProsecutors say the suspects each face two hate crimes counts, one because of the victim's race and the other because of his disabilities."
"reference": "Four people accused of kidnapping and torturing a mentally disabled man in a \"racially motivated\" attack streamed on Facebook have been denied bail."

BART: "prediction": "Four people accused of beating a black man and forcing him to drink toilet water in a Facebook Live video have been denied bail."}
Relevance: Great
Coherence: Great
Fluency: completely fluent
Facts: Victim was white not black.

T5: Four people have been charged with beating a white teenager to death in a van in the wake of his disappearance
Relevance: Good
Coherence: Great
Fluency: completely fluent
Facts: Victim was not killed and was abused more than just in a van.

LLAMA: Three of four people accused of beating a man with a toilet plunger and forcing him to drink a bucket of water have been denied bail
Relevance: Okay
Coherence: Great
Fluency: completely fluent
Facts: Made up facts

TOPK: man who a man a man a man a man a man a man a man a man a man a man a court has heard.
Relevance: None
Coherence: None
Fluency: None
Facts: None 

TOPK_NOBALANCE: a man has been jailed for a man who was ra man in a man in a man in a man in a man
Relevance: None
Coherence: None
Fluency: None
Facts: None 

HASH: Hundreds of a man was sex abuse a man in a man in a man in a man in a man was he was sex
Relevance: None
Coherence: None
Fluency: None
Facts: None 

HASH_NOBALANCE: a man has been jailed for a man who was ra man in a man in a man in a man in a man.
Relevance: None
Coherence: None
Fluency: None
Facts: None 
