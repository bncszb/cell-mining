select fa.key, fb.key, corr.r
from (select *
      from correlation
      where abs(r) > 0.95) as corr
         join feature fa on corr.feature_a_id = fa.id
         join feature fb on corr.feature_b_id = fb.id
where fa.name != fb.name
  and not (fa.type = 'cop' and fb.type = 'cop')
order by corr.r desc
limit 100
;


