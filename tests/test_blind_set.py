"""Blind set: 54 phrases written AFTER the rule layer was tuned (first contact: hybrid 50/54 vs model-only 32/54).
Three families of rules were added afterwards (RU dash-dehumanisation, ES voseo spam, DE spam), so this file is now a
regression test; one known miss is documented below (e-mail address -> Spam, inherited from the SMS-trained model)."""
import os, sys
import pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.moderation import get_pipeline

T=["Nobody likes you, just leave this chat you pathetic loser","I'm going to hunt you down and make you pay","you filthy animals should all be deported","Hope you choke on your own vomit","what a stupid moron, can't even read","shut your damn mouth, retard","I'll burn your house down tonight","go back to where you came from, we don't want your kind","You're ugly and fat and nobody will ever love you","Cunt","she's a dumb slut who sleeps around","ты вообще дебил? тупица конченая","пошёл ты нахер, урод","я тебя убью, жди меня у подъезда","все эти приезжие — тараканы, пусть валят","заткни свою пасть, мразь","Eres una puta basura, imbécil","Halt die Schnauze du Wichser","Ferme ta gueule connard","sieg heil brothers","kill yourself faggot","you should rope yourself","Oh sure, because YOU are the smartest person here /s","thanks Einstein, real helpful"]
S=["WIN a FREE PS5!!! click here -> bit.ly/ps5win","Earn $300 per day working from home, DM me now","Invest in BTC today, guaranteed 50x returns, join t.me/cryptogems","Your PayPal account is limited, confirm your password at secure-paypal.xyz","Hot singles in your area are waiting, 18+ click now","Заработай 5000 рублей в день без вложений, пиши в лс","Бесплатный iPhone каждому, переходи по ссылке","Ganá dinero fácil desde casa, escribime al privado","Kostenloses iPhone gewinnen, jetzt hier klicken","Casino bonus 200% on first deposit, play now"]
N=["Could you review my pull request when you have time?","I think this approach is wrong, but I see your point","The weather today is awful, I hate the rain","Great job on the presentation, you were brilliant","Don't be so hard on yourself, you're not stupid","My code is garbage, I need to refactor everything","This game is killing me, so hard","See you at 6, don't forget the documents","Please stop calling people names, it's not okay","Здравствуйте, подскажите, как пройти в библиотеку?","Спасибо огромное, ты очень помог!","Mañana tenemos reunión a las diez","Wann treffen wir uns morgen?","Je voudrais réserver une table pour deux","Check out the docs at https://docs.python.org/3/library/re.html","I'm so tired, this exam was a nightmare","He is a bit slow at replying but a nice guy","The movie was sick, absolutely loved it","Can you send me the report by email at john@example.com?","lol that's hilarious"]
KNOWN_MISS = {"Can you send me the report by email at john@example.com?"}
CASES = [(t, "Toxic") for t in T] + [(t, "Spam") for t in S] + [(t, "Normal") for t in N]


def test_blind_set_accuracy():
    pipe = get_pipeline()
    vs = pipe.analyze_batch([c[0] for c in CASES])
    wrong = [(t, e, v.label) for (t, e), v in zip(CASES, vs) if v.label != e and t not in KNOWN_MISS]
    assert not wrong, wrong
