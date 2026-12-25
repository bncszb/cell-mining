select fa.key, fb.key, corr.r, corr.n
from (select *
      from correlation
      where abs(r) > 0.8
--         and abs(r) < 0.9
     ) as corr
         join feature fa on corr.feature_a_id = fa.id
         join feature fb on corr.feature_b_id = fb.id
where fa.type = 'xai'
  and fb.type = 'act'
  and fa.name = 'PLP1'
order by corr.r desc
limit 1000
;


