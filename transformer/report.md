Pos_enc, Decode_method - BLEU Score(out of 100)
RoPE, Greedy - 3.12
RoPE, Top-K - 2.27
RoPE, Beam-4(500) - 3.26
RPE, Greedy - 3.70
RPE, Top-K - 2.63
RPE, Beam-4(500) - 3.93 

For a given postional encoding methods the order of BLEU is Beam-4 > Greedy > Top-K (10). 
While beam has the best performance, it also takes the most time and memory to run due to having to keep track of B beams.

RoPE seems to start at a lower loss than RPE but both seem to go down at the same rate as each other. RPE still has better BLEU scores than RoPE even though its loss is higher. RPE's possible higher losses compared to RoPE can also be attributed to the learnable present in RPE's biases.


Some translations:

RPE, Beam
decoded fin  Tämän prosessin onnistuminen edellyttää kuitenkin ajatusten ja ihmisten kohtaamista, mikä puolestaan edellyttää valtioiden parlamenttien osallistumista.

decoded en  That represents a great challenge but also a great opportunity, and I will be interested to hear the Commission's response to Mr Sakellariou's suggestion of a European Mediterranean water agency, winch seems to me to go beyond the Declaration of MarseiUes of November of last year.

generated en  In this context, the European Parliament should be able to participate in the process of enlargement.

RPE, Top-K
decoded fin  Neuvottelujen kuluessa on saatu kerättyä paljon arvokkaita näkemyksiä ja muuta aineistoa, joiden perusteella komissio voi määritellä paremmin vihreässä kirjassa esitettävän toiminnan panostuksen ja suun taviivat.

decoded en  The promotion of mobility is in fact a form of employment policy. This needs to be more widely recognized, and does not only apply to Europe's border regions.

generated en  It will be possible to give aim at this very close and the Commission to enable us to make sure that they are able to work out and to do this work in the Green Paper, and that is a very important step in these areas.

RPE, Greedy
decoded fin  Puhemies. - Kolmas esille tuotu asia koskee yhteiskeskustelua maataloushinnoista.

decoded en  President. - The third point concerns the joint debate on agricultural prices.

generated en  President. - The next item is the joint debate on the following reports by the Commissioner Monti.

RoPE, Beam
decoded fin  Puhemies. - Paljon kiitoksia, van Bladel. Huomautan teille kuitenkin, että asianne ei koske istunnon pöytäkirjaa vaan sanatarkkaa pöytäkirjaa, joka sisältää tekstit kaikista puheenvuoroista.

decoded en  President. - Thank you, Mrs van Bladel, although I would point out that this does not relate to the Minutes of the sitting but to the verbatim report, which includes all speeches in their entirety.

generated en  President. - The next item is the joint debate on the Minutes.

RoPE, Top-K
decoded fin  Maailman kauppajärjestön puitteisiin liittyvä kauppapolitiikka muodostaa vain 20 prosenttia laista ja siksi asia kuuluu komissiolle ja parlamentille.

decoded en  Only 20 % of this act deals with trade policy in the context of the WTO and that is the prime concern of the Commission and Parliament.

generated en  However, we should not forget that there is a policy, for a long term and longterm interest.

RoPE, Greedy
decoded fin  Komissiolla on tällä hetkellä ainoastaan kaksi virkamiestä näiden tehtävien toteuttamiseen.

decoded en  At the moment the Commission only has two members of staff to carry out these tasks.

generated en  The Commission is therefore responsible for the Council to take the opportunity to take action.
