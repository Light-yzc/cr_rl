"""Deterministic Schema-v4 unit & spell combat physics lookup tables (1467 x 16).

Extracted directly from CrForge 16.635.3 CSV tables (`vocab_sha256 = a1edba1fe5a0216d`)
so `StateActorCritic` has zero external filesystem dependencies on any host or meta-device load.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import zlib

import numpy as np
import torch

PHYSICS_VOCAB_SIZE = 1466
PHYSICS_DIM = 16

_PHYSICS_F16_B85 = 'c-rk<eT-d26@O{4wYK4_N<&(}Enm{z)GoYkXU^PxXkwbKNwM-r3mUAXv9_svME;PtCRCv{LRMuH8q&2iLK-cCgl#q@8i{Q*SqLN=qZT#+l&n@IF*G!U5XJYp@7*_d=FB-~?#J#1oIjejzjw}@Id|sFnKNf*YBjbbwVdUrir`Xz3^u~I`b)sGNL?=9xDLy=b%3s)!+H77gAu)B%`E6gB7frJ8}xhXn5Ojip0c=m^?wPDYnuMJroYcKn&NLvhQEiu4r7{Y-xLVjhZb<<YyH{Rsee(EcPbwu|Ar=(){o*v^lyE?BqN{c{^la>P&M%b>oRy;Y4Nw{@6bLT;7|1*`S|AKr|@w9k?GI>e(<24S|jYAIq2sV-qla%`_vzXVST0c`iJ%XhLP`M<2xCAH-nF>RBlARy|7ac0VRK}M$3=(|9m*7KNR0RgJ-`C$oY>eioY>j{VASU_&^80rzu}ec~T4@-;btGM0O`cAEK_mVo*NT7vHXh{*PV1?$$pI?e<rzpTPKhRQ*DY_6hB_Z-MK7hTp^H%QNE#x5Iq@qxf_5eEsDV%0AQbSB+=>|GISnsiXZ%2XFt%;ZK$)bTnQ*|KRvG2K&lL{W0r@u>7?DkpKH7fnV0Y4dVW5jia>wdapUv!a4r4izlhYu0I3Y`)dtP%a+C5-Y>F0Me$tYt4~*p*Xn;$D|OqxCzyR)rXE+;_eaX(%9&p>^k47NBY2-)#^6Hw;P`#MLF@l*IHfmV7yW%31^Y)M$NUi?|Bh8s{waM~xMK&mz)`ULhvK+X|7V(--u%fA0G>q#m@gZT2mGT|`g(o4p~nC9%=}su-=xLzrT*=8>$~`V<H&F0&9dK6@t0M)-{sHM&+9MapC3W|n`qpf|5E?{FihwvD8>H{)IY(<_cXS?4$+6~U$A|9;px`;n`=KOKS6)Q)nDTBza$aY@8KKt5j(!&;a_C%4f6%({NMlMA8b4@zCUGtr@i^lvfm#u@9I${#%m7VEbn6W$)eZ@@pzEG#D7Z|`4g6Z;r3U?U-tbh{rsb;pCKrQTi&#XZ_`t){uNvwl+?d@{yF{od4?n9hV?$>#Y<`ZMdL|GzO_vMNb%XRZyhf|%@_O1>1PAHsv>ZtysAX?=iXl*(;WXP!}gD$|GUF1haoaHzZ{V7ySDq!TR{*%l;Mbc_rSB7)_;$t=>OiNrM~YAa2$y**0gke_)@*6wZ9sy|2EU3hmtUUPST_E=Z2*1m&N7f>z{^{esyxg`q6~7|FQEAII+&+^NWOk{`Fyy{w{M`4J97E5zU`TtN-WHpZ2(O{hOoDv~x$ge|Z!R`S~#v?%2V@unsK$xAQAYze~Z_bC>`3X7~r=<9l<(_Y1UdHgKzb8{k5q;*&xD#-)#q&vNz0<7oW+UwT;6`9;Ih^#{klT3ix;MC88;dRy`3-194EpW5?J+4h@nSu7rmpY>z;1%|PIMyh{r{5baOf#$bG<`+}2{YI#Z`e-7gFM=mX|89@pT`;0+WQN}e<DZPU`57VpbB&|l|HtNDvVWvFxBiQw4{AKWd=ebd&l&ZqI<`){J}QdK^HVYTW)pAAcP=c^RQ_s;$Lv4k(O=d3`#Jaj>HK0xe`q-f)cQ=U|MKw6{@JANNAiPfect>P#8;E~(E<L}y66Ih@DJf$`+9X|{Tz}%3CXt?R%7|0DgI69C-Z-i{(-eWxPH1#=Kpi_L42K|agN>?(kF1`r}-ydPhj$}YV{W(GQQ^gZW2yr_b=udekt@6!f)3*RjGKSf7xyym*2zZ|HS#94c2nM-{^zoCR0KEMcWsfUlr^hzseV1%0K@*{rk9Hpw6Cuh|0e|(3!KE{?`-wn41mS#cNLft8jjC_zw!}uNv?E%4*X|%zw~c{49I^#=@ro@gK4{$sgSxu-4}fy&rL_{hu>5&gritT(W;5Kc9v75AOV3`YSslekbC8B6w7M`o*%(Ey&s@YrmkD9Qr9kzAzq)pRWg6Kg(d)_3trU8o%Vur+D}vJjm?N&uWRzFUZKBu<i5k*BHD_AJp%5`+O}WA2mNG5%DR?{!siS{STf0xq_Xa4Ehfe`pEco@$oeUVgF$nJRupMZlpKef4T==NA|~N4^PiW#N>Zq^l|*xO8I;8J90j1PP+D~`I}(;w`$yz@AKwHQvO-PIr|Z}f6c8=Of-GKew~C-pw|EC_fLej!Qnq_{@q>w7tddho}b$FJ6vMUA09PS|8vHNhhLS9lKBHi7<vv5d>@dmp95peqTdaH^?5?fpP|~r=hvwH<;3GR!1Tho#GQR~bbT|x_#XpO{oM^$0u`UT1Fj(PJ7?&F{?+A-f5qXPd>s9E3f3=_k88hwKBT?A7zb}ONc_urvwvlsAFURj%l3QuU)}RBW3bQNpL5~|TbTGoH161seL4aU$uGSh0ii$Q-=F00_ww_@`t#<ev1aSh^PvfYXX%6M`$t-MJ^%WxwSIrIzjB<He{Sik#&hd$nYv4b?aM*U*&o_JMChIVxzl_D_rFTRe+`-Ym5TB&X20d}EiAsq?N1~2={}(2d-pZhx0HQr(-Zinmi;2>uN)N0hqUifa~xS8+xB}gQ2KG`i}FYCO**1}g#I@&`4eWnQ54S`zf?<gI)8-whjjgtqx6vH-|wF}Uy+-hIe)?DznZiDD~)HzzkNQciBFnZ!|OlR{5xsp&i_2Dip>vmAYbMeTL)G&`v)c8DcCI=e>vNK3btkA`;LG1ia8&U{cn}4eu{q?^%vov6aOlVtI<zH#|IN;{h0UrdgFUyZAtdIBKceKZTkMYzv@7IHU9in_I`-g-|J`8I||8Pu;#~i6g~gGBikP?N-sbEm%0DKX`eKI5vQL!JotU@OrqkS-uQhPJ_<$h-#q#%@l-#<S9I`Cx9ktOn>fzwHI|6yl8-AG|89OQ!r#gN<>gDye{u3laOeAdzlj%_zXJ4}eO9dHEouHv<#Wex;*4*Z{~)!$D%w6v@Wk?e6UIKx6MP|@P{{fH*^fU<&Sz5c2i89e0nP8XzTb)R=1-*mU#;o$`N8=!+`g)C^nB+5cw{|#eymJ9Da=2(e*X(BP*c4AIr^&cGWTb(_<-zuEP`Lg;ZV}~T0*{;KPJ3iB1ii;{41tf{!V-*di{Nw$#MUWb-(XpGxz)EkAE1Ue7t>6F#q6wvrp0IZ}&;hPjdXL#sh`EU-wLNeQVt>fE4unh6z{?X?~*ge73Cq+AQ!7mV;23KQaCn!yC-~NpB$j#f$4n>z+6`Sx)JBhja4h$A$eD(Qmo;H-zSAY5p3QA7ssodrT?uH<|r!|7wS2v39_`qmP{5BI+-KqxQQF=acupSa_hE&)6>xzg4O~RK8#8Et-~Z3wggqMElCnpEv(LWY+Qdsj~aw(E9I&<v{0;Er*EuJ^GbqflBYknS=b;2bl90V)~f;^N9M3;y;7`knvj%=h`pfPrc6*C7<6v)TCbG-|tMvAHwuV|3mp(_rqQY`^_;KJvzQVq)&I^SLpjU|AZSg9Us0?hsW<ho#9X8fpS_2`RAaoDThARes}3P`%@GT$ak>;WPZ2(o9+Ga{$1(uNB@19cKttrX-&T`GtJyTT@=3=O2C8f=d{}wZ2tj+;CB4Yi1bIi-y_m*Jb&!_@$YAH_fsQfj9DLz#oixI)n7V3WFqJh{apZ0=_x6WmZuo~ark$Eif^8PA>@8@yMG;G_z#i!RmI!4iM-!w0~{jt%i%5goc^ELe=PO;g!L19zKD9i(<xUo`SBC6c<X%nwcUSiW9omLxqqsUjK8=37%g!B??YyVq3lQ1_$6|B)W6%+>>t$qshdOlXKnmE{QfTgea`Cfxb|`O-)}$1zYP5rX<xN?)$#2(oQc2f;o@_H3_XJvzJIAvu>E5FzYU8F)&D<k78>jR-{||T&%i>HYkUdiD-}oH|6Qfeo-c66pOVji8NWA_KVB5CRm?w#{{aGc(xLAq_gC*X&$#=yxc<vIKiR1TBEMhJ?;rcVw?X?~KtI0!80f!o`b{ME<6)Sx-?x?ckCOOkWDGbg-^AJ}^8MAe{CV1!)a3aSRlHA8W_+di`>0jdFYTYs`MTHPFdl#H;99spERWCH>x(A;VLU%2PyJ=cPwA%;{IiCNkH69KAH(tSrhQt;+`qh%ir=UV{~Z3u56mtqzR&V+zn>7qdl>vGnC|-5iFbahcJ_Xggqoj@8hZZ9g*O7Y<ot@W{%&CRLx$St@t=kUP~Wd4oQw}l4b<k#{Sb(Mvk@5or%c?BFX>*{`dWJbgR{SMn^_99eOQX=vX8`h`tbWeNrt~GA16PK4|@EeEdF))VJE*oDTL>GAL6j0`Dbuc{+Hnk<o(%ocw{|wKHuSwl=oCvew3cNKZI{zrX1At{IM12`J+WY&EWL=J^{+Pe&1G{KjEA|^fLJh;`NDa{%17K@?T5i5%Qzs_qk?I-LbkBd%mcAJRskHJMsna*7;XN{+g8kb0PkThud+SJnwhY^3(Eh`9*V$+wtMd`OZJ;P44?lq5CZm`mF;Fy(GVar?>J0d(5Gj{OaiO%dIbdt`E)3Updd;Z_`Ui|BAsCM^DSY6^iob^q1oD^Mx_-A;r|M#PU^xEB^faj})?gviy%>P2aCS%<P|`K3oL-Ea8&(M>+k3?=Q0LO9&4X`uvE9|DbE%y7_zeDJy?3t;c>Je!mHNuW|D8IL9B!e{<@O&VS6@FNM&5nR%b`5{<^+`#ST-qU`;XwVHSSJXd_bbE8px5j?quexK{fHBs?d$A9?~bN|4lrdN)m=cmrqMedI|$2?o;{MkhbeZK2J_I#HYKm9FS)9~&W&Xj8!BLAo8{m_B<?$?^@Gvxet?4DKd`z~whhRV+`4X^rr)}&DTgWq>AjFa!zw{h9~niPFNzRdkmNdLG1`X%xeZ(jiC@(YXR$3@|2IYi~ZDThA#eaNcY$LIf%?VCOQS9brNaQ#W!$6)@-q!!_F|J@nCPn%moWd8#GNvnS9{;%g7H2w1pT7KvK$xwbz5Wm)xqF<^0-J<aK1@{aF_YXw-4{UxHH@`Fc*L&jf%gDYnMvniN>OJK9u^AjKr<IsLT6(beW7GK13Rnz?e-jrU=I>{Z%ip!mC!B$4?0py?kGX$_ryq=_m*Gg6*46Ug-Y;06$L>Gqg5#6J<HkR+Kl!Exa{nsD<>$|x(yQkY-dTgC<NId42%Pwpv%f!r#doas-^<{OAOh#)^Y96EuMXo|2WWZ@=j$(qTlL4^PmmzqlXpK=eP;a;T%SzpUOkk@zsBgR#?k)MkI!FN`)mIEwoLWA_Xme@WPU{S%jv%y+?}5#II6$bbfAB6{SS}-IP$N6*GTy{vGOg39Pv9&Ke~%gV>op2w{$W6E`}O$zsU=5i}K$8;QW6pzWf4g1myf?Ul(7XsPm`o`X%zA@o)6~JZ$|Xou8fdO@J3auLa}hGCU#hX#IaUIV&F*-<Gzobo?e0MURxF{QJT2?=Kbg|Ei8p>RH9(-`D2er?CF-EiH`kp!d)0f)P#c=8iD_Cx@f&J4d{jyhP6mo-=+ej1Lpv_XKl)ZZz(ceyn{F`}gCF{%%pUecs6Ae=cBTY2p6^g_^x+'
_SUMMON_I16_B85 = 'c-lplWpq&25`|~>%;4_s9^4&@OK=VD?yiLrv{>-qmf-H%;_gt~o#O7$Y2S~x&YC%Uf3wfI`H_1QA|{ZKl2HVT_@9bGQ7IZlrx@;HQEZAsaVZ|frvOPvi6}88p`?_IlKU(rrJ~f7hSE|xN>3Rmqh~Tx7VlXp8)c^)l+#^q%0qc6ALXY4RFDc$VJbpJsTdWf5>(QsrKmKOp|Vtt%2NfZNR_BE1v;%t)u=kvpqf;RYEvDmOZEKbAZkDjoiwH<)RdZ0b80~?sTH-RHq@5dQG3sHq)yb?_pa29x>FC=y{I?!p}y3Q`uptP8ce^^5E|<J-x^LMXe5oI(KN=-jiqrko+da8p-Em-Xev#k=`@2vX{PJhG>7KWJep4nXdx}4#S}*2w1k#ATTUxzC9R^>w1(EwI$H1dZKO@KnYPeY=i6xq?WA3_oBnXUhxXDw+D`}QARVH^bcBx5F*;5s=p>z@({zT;(m6U$7w9j#NSFMsD|D5v(RI2(H|ds7?$BMjNB8LgJ)}qU*c1O>FX<J%rZ@DK-qCydKp*K7eWow;mA=t;`awU5m>DemmW(5CM2^IfISNPRXdInma7>QHu{jRM<#-&Q6L3OK#ECfxC*=T1&M7!0r{dI{hSPF7PR|)QBWL2woP`58t0%H^4$jHBoaJ$skMnZ@F6g>27ja*Vi*pIrzi=ro&1JYOm*etWfh%$)uFQd4#WU5oI@jQuT#IXS9j?puxIPDQxHaTP+}K@HZpO{I1-Il@+}d4RZpZDpgP-igow<wqZrq)Fa8K^Vy}1wf<$gXJzyo;@59VKeHk5zkVI0iEc?6H-Q9PQ*cp{iXyoc~a-zV{8p2Aak8c*j?Uo&|Y&*nKim*??(Uf{V<Ud&+}&P#YHFXQFBf>-h?Ud?NGEwAJCyn#3JCf>|jcq?z??Yx6`@-9F32mi@?c(1$te1H$~AwJAU_$VLa<9vco@+m&eXZS3i<MVvM^B4INU*;=(m9O!2zQH&77T@MOe3$R>eV;w#uM9llzxgRY<LCT>U;3%n{D$B1JAUu<BY$%8#dF{IJOALH{_^_~2o#10h=@ptj3|hTXo!v&PGTW8;vg>KAwCiyArkqX1WAz$$&msnkqW7i25FHF0g?t8kqMcR1p&zFlkCWWoXCaT$b-Ddhx{mjf+&Q-D1xFWhT<rJk|>Q*US&`g<xt*zMN~p%1fmM6q8h5B25O=fYNHP7q8{oa2o2B>jnEiP&=k#_wLnX>LTj`^TeL%abU;URLT7YAS9C*n^l;t_Vg3__p&$BV00v@^t6wn$L-CvQU<}6yjKnAeV+?-BSd7DXOu$5hxSxzEn2Kqbju{BWOw7V;%)wmD!+b2jLM*~!zdiiFCoIEqtni!H+G?zEzYgoM!S_wrj4jxTZSHqqCw5`C(?78Xd$AAuaR3K#1c$wj;uwzO1Ww`<PJ8Ao&fz>R_~ark;j)vfxQ6SlZsHbh;|}iP9`54-9^w%m<B9X9c!uYAftPsY`R90xcX*Ev_=r#Vj4$|#Z_a+;r+@lcAR;Oz5hS8SlF0tuh$_(}y0e%POJYkLiR&u9^MsN}61z$&$t1a?kd%^2QcD_1E9oS?WRQ%KNis_oPiB>Dl3j90PFJ}lkK}chUkXS;*M+5s6qRC5N=QlhMM_C&DI;a2oRpUeQc)^NWeJojQdO!+b*UjWrIu&wNL{HX^(9CeNJD8Pjire+m1fdhT1ZQ2C9S26v~|{AI!H(9B%S?CSLr6*rHAx%)?4~WU+E|PWq=HnK{D9qL%e>IVG=CEU5}Je?#IaQGS*dy>kwa)WU@?=sWQ#`3<>o<%PYWZp3Ij8vQQSe3zKkJB1>hNESD9sQdY@oStDy@ovfD)vQakqY>RA_ZL;0dJ7t&bmOtF@k-f4{_R9e|D2L>*9Fe1POpeP5IVq>)w4CwzIXN#E<S)4>m*lcsk*jh|uFDO%DYxXdtGjYf?#lytD39c^Jn{RV$}@Q`FXW}XlGpOa6YrdUkdN|7KFb&RD&OS0{E(mi=bjZRsu~~>G@?dwA4Q{TG>xt?G^WPV*cwOUYCMgv2{fT5(!`oXlWH<et|>I7rt)-vrqy(sUNdM$&7_&#1!z{yrr9-z=G0u8+wab+`82=tf?7xmyDzH6w78bgl1@r#X)U8=wVams9w3#x2Wl0qs@1f**3g<-%V{00tM#<L25AFrsExF-HqoZqOq**9ZK<t1(MH>9J8iEWw4-*?&e}!0I_a)Gw5Rs^Z||%9w7(9}fjY?j|DF-3!!%fj>j)jGqja>d@j6z=d7q#Y-A&TTIz^}IG@Y(9G*oBmES;@$bgob4>jGV<i*&JuX}FjF9_Vsip(|aj)-}3T*LnF@!24$1qFZ&F-?&+K>Mq^w>QCLHdv%}g*8_S`59wh&qDS?Z9@i6kQcvk=J)>v!oSxSUP6OnaUe+smRj=uFy`eYtmfqI8zV7LLeV`BZkv`TZ`nNvSXZl=U=u3U2ul0?-)pz<{Kj=sO<o=6()o=P;f9OyDw~y_Mzx--u5iFub^4;Hmi)PU+hQ+j47Te-jT#IM%ErBJpM3&f+SW-)7$t{JYv{ar>V`(j&rMC?3GP%!U0hZOWS$4}|IW3pvwmg>C@>zZ>U<Iv^6}BQ))QVYgD`6$=7c1qyjFq)=R^BRDMXO|$Ezqi1RjX#zt%lXKT2|ZYSY4}U^)1L6xC^qz*2J2+YHls8rM2?swz0O>&Q%BNXq~LHb+NA2&1XHVr}eVl*2nr<KkIJ;Y@iLY!A^(RP(L@!f^E2~kv7Uk+Zg-Z#@aaN6KtY|*d&{5Q=Cq-={CbcZKln#**3@K+B}<Y3v8h+vc(o=;kLw<+A>>iD{Q5$vemZ6*4jE-ZyRi*ZL-a_#kSfu+ipATAM(qzP5'
_UNIT_WORTH_F16_B85 = 'c-n=QZ)jFk7{H%MR+IK+Esc>H8)->JQ)j!+xqqH>cJI3-r61bH>VwKY4BS46GE!F)T$Z|omtcfU1sM%`HHH?33ls}N7lJlt+Xr<*MieoEDH^z*=bZcg83^4U_uO;NJ@+~1JpaxG066D?fy`PBa2O#YwcWH<3)~9lJxGq==lH#bL|U)osjxk0kLKkoQ;7iYVI^KAfJ%N!pD;>!xRrF^yV!;oz2Avt*y|Df%U?{=*CI7;Lx=%ps7-HTd9P`%aZeQTKsP@9N@^c#fqQ5-18@)zqALd}9Yc&SJ2|a~B7y74%j?s(K7Y%Mhn?%kyw3G@w5%&G%n|QmUF_0a#wk3aCdvc(dCVFVLf-YWRPNVBZ$@A~LBUDO;$h5keU6suEIy}~ibOik64G@M{Qs4a)n39fRi-W>Bw2k4<#r_`?`vT?DvUQp{%R=cTW}qv&zQU3QC>kWa%txEEv#09G)VtYHG0&@I+#`0b(X)ZM)%d1CY4r@_zREvA`%<hKGs#8p2S!5a0GFyb~qhg=9w-Nmt5~)owSl5dis#Wa@mp<u0l7*Xu7MX8q;}`?YN!ye2oO2vx$L~Ms6;fz`yGW;9m{}wzbR+wy$8_Ewn*xAwk}*!Wv$U_O$nEunMQ?s_hl;aSYPVXeX~@8M$3IYGDWMpv{qBHIbBfXyLl8N?XsQw*E=><g?HEFGLRTPvIo5p<ms?Sd}uR`cq`xjM?w)FYd&&2LRH;@fbMmLp(^Sh0-x2G(sEo2yKn*2uM8|IyhoFoL%ER)K7cZ2OikFho$xeQl@rI^>$thC2_(rV&7*{Kjmi?M^{~=Hah*XMzIWkJS_FUe(5vwbdT;^UC(oQEV>ik38nS~6{BK2bQIz`u2e!dcH@)md5bld@zqFhdlUa1v{G+GgLETuK)f|bV}e&XqifBK<hF+K(2nKUuLw^>x9NmPNhWYe59tYx>ml8xiW;~OIy+b6eO-;#Uz=L!j$S7FV_A|V()H%^N&Jq6W_~sgm;oMd%jRK9Gg@+UT|T?@1mChph-W<X9<qfWS}RYm2Tz0!@JEcZUWXQ>cF}XlTo=7QlDm&=z5-a74MF5u*?wN$f}CJ-;T1dQO4ig{Bsh=CkzloyfVNnThz72kopzS2ar~^^Q#=(+U|Mva%M(q<JZSn=3(z#?eG_tQSbuRbBIO2U`^>B-D?f*MN_J7ad|NgxS8@ktxoXjY5jY3%jMF&HxeQDVCHNgp^9|-{w*4(R-^2%;58GAFvD`VDqkQ~q(Lz4+w+6q_3Tjml8_qj9oa57Q&P#pCx5&wo_mTK43ROzrTxb^QT3xTtVl7K-k09yA-a^j)(Vl$}58wcL>P6j$h|*fD&d?d!$H*I5Ya6cMb0mvz<Cs_LG{Tv$%XFFBtWSuy1rTgP#}r9>il%5=AT1#u^N+c#U5BGlUdw4MaNF?d3-@)A)%t;6l4g8)*JjtSJP^2-in7@vaq54iSJ4-FHnwoGk?LsHlN*u)`hfmQ=fYgL1m%6ixg+O;;yY92J0SB&Y?t(Cq3F3~s>V{~@^EGn9gtaM1pbC~)9oTI33Ni;H1Bm&rAki^dxDgxW1Yxp30uO>HLI~FSa5P0iB}b>P|og~>lVZhg;@Ao;An>UC9-~MbDel)YrV~=(&tNd<(5CnzAibq1M`TV=Nc-)F|Q)52pghuU+U6w|0x$}NdPV%CT;b0S9#mY-TWup@9&`S=U`X%h7w9_VaMO24|Esj;CtNO$NsjrS-h?f_cptlcwis8n!GJ)!3%qWPTspG`H*)v933Jr6w<gTjO@i(HLK>lSyhe4$$BlMCy-sQ*zzp0J!6ic1=*;Ys(E}3<^g{@Zo_K~_&KYKnMeRi|L9`TxF9DwBqxKD!66dd-`*MPv7GHWy8|4jaXRAaoP{>)Kjd#TV{O9Ea$kV>`Nj+MsTP#=tjGSXQNNnNA4IzSH<8o1939-p+471f@S6DV`XjGQ)qC~ce_G{#GX'


# Deterministic fixes for AreaEffectObject / rolling spells whose CSV damage lives on
# spawned AEOs, buffs, or RageBottle rather than Projectile (1-based vocab row_id + 1).
# Columns: 3:tAir, 4:tGnd, 6:aoeA, 7:aoeG, 9:curse, 10:buffAlly, 14:dmg
_AEO_SPELL_OVERRIDES: dict[int, dict[int, float]] = {
    1058: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 10: 1.0, 14: 0.60},  # Rage (AOE swarm clear + push buff)
    1416: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.60},           # Zap
    1430: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.66},           # Zap_EV1
    1224: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.685},          # Snowball_EV1
    842:  {3: 0.0, 4: 1.0, 6: 0.0, 7: 1.0, 14: 0.66},           # Log (ground AOE)
    93:   {3: 0.0, 4: 1.0, 6: 0.0, 7: 1.0, 14: 0.64},           # BarbLog (ground AOE)
    332:  {3: 0.0, 4: 1.0, 6: 0.0, 7: 1.0, 14: 0.65},           # Earthquake (ground AOE)
    1012: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.85},           # Poison
    829:  {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.92},           # Lightning
    1320: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.58},           # Tornado
    503:  {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 9: 1.0, 14: 0.55},   # Freeze
    1115: {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.72},           # RoyalDelivery
    586:  {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 9: 1.0, 14: 0.55},   # GoblinCurse
    292:  {3: 1.0, 4: 1.0, 6: 1.0, 7: 1.0, 14: 0.82},           # DarkMagic (Void)
}


@lru_cache(maxsize=1)
def _decoded_numpy() -> tuple[np.ndarray, np.ndarray]:
    mat = np.frombuffer(zlib.decompress(base64.b85decode(_PHYSICS_F16_B85)), dtype=np.float16).astype(np.float32)
    mat = mat.reshape(PHYSICS_VOCAB_SIZE + 1, PHYSICS_DIM).copy()
    for row_idx, cols in _AEO_SPELL_OVERRIDES.items():
        if 0 <= row_idx < mat.shape[0]:
            for col_idx, val in cols.items():
                mat[row_idx, col_idx] = val
    summ = np.frombuffer(zlib.decompress(base64.b85decode(_SUMMON_I16_B85)), dtype=np.int16).astype(np.int64).copy()
    return mat, summ


@lru_cache(maxsize=1)
def _decoded_unit_worth_numpy() -> np.ndarray:
    arr = np.frombuffer(zlib.decompress(base64.b85decode(_UNIT_WORTH_F16_B85)), dtype=np.float16).astype(np.float32)
    return arr.reshape(PHYSICS_VOCAB_SIZE + 1).copy()


def get_unit_worth_tensor(vocab_size: int = PHYSICS_VOCAB_SIZE, device=None) -> torch.Tensor:
    """Return deterministic per-entity elixir-worth tensor `[vocab_size+1]` float32 (`0.0..10.0`)."""
    w_np = _decoded_unit_worth_numpy()
    target_rows = int(vocab_size) + 1
    if target_rows == w_np.shape[0]:
        w_t = torch.from_numpy(w_np).clone()
    elif target_rows < w_np.shape[0]:
        w_t = torch.from_numpy(w_np[:target_rows]).clone()
    else:
        w_t = torch.zeros((target_rows,), dtype=torch.float32)
        w_t[: w_np.shape[0]] = torch.from_numpy(w_np)
    if device is not None:
        w_t = w_t.to(device=device)
    return w_t


def get_unit_physics_tensors(vocab_size: int = PHYSICS_VOCAB_SIZE, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(physics_table [vocab_size+1, 16] float32, summon_row_ids [vocab_size+1] int64)`."""
    mat_np, summ_np = _decoded_numpy()
    target_rows = int(vocab_size) + 1
    if target_rows == mat_np.shape[0]:
        p_t = torch.from_numpy(mat_np).clone()
        s_t = torch.from_numpy(summ_np).clone()
    elif target_rows < mat_np.shape[0]:
        p_t = torch.from_numpy(mat_np[:target_rows]).clone()
        s_t = torch.from_numpy(summ_np[:target_rows]).clamp(0, target_rows - 1).clone()
    else:
        p_t = torch.zeros((target_rows, PHYSICS_DIM), dtype=torch.float32)
        s_t = torch.arange(target_rows, dtype=torch.long)
        p_t[: mat_np.shape[0]] = torch.from_numpy(mat_np)
        s_t[: summ_np.shape[0]] = torch.from_numpy(summ_np)
    if device is not None:
        p_t = p_t.to(device=device)
        s_t = s_t.to(device=device)
    return p_t, s_t
