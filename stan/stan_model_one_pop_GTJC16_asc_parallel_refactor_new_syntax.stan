functions{
  vector felsenstein_block(vector p_matrices, vector partials,
               array[] real genotype_tip_partials_r, array[] int total_sample_size_topology_i) {

    int total_sample_size = total_sample_size_topology_i[1];
    array[total_sample_size-1,3] int topology;
    int col_per_shards =  total_sample_size_topology_i[3*total_sample_size-1];
    real one_over_16 = 1.0/16.0;
    real log_lik_shard= 0.0;
    array[total_sample_size] matrix[16,col_per_shards] partials_internal_nodes;
    matrix[16,col_per_shards] left;
    matrix[16,col_per_shards] right;
    row_vector[16] all_ones = to_row_vector(rep_vector(1, 16));
    array[col_per_shards] int site_weights_current_shard =  total_sample_size_topology_i[(3*total_sample_size):(3*total_sample_size+col_per_shards-1)];

    topology[1:(total_sample_size-1), 1] = total_sample_size_topology_i[2:(total_sample_size)];
    topology[1:(total_sample_size-1), 2] = total_sample_size_topology_i[ (total_sample_size+1):(2*total_sample_size-1)];
    topology[1:(total_sample_size-1), 3] = total_sample_size_topology_i[(2*total_sample_size):(3*total_sample_size-2)];
   

 
    vector[col_per_shards] log_scale = rep_vector(0.0, col_per_shards);

    for( n in 1:(total_sample_size-1) ) {//rows

          int from_left = (topology[n,2]-1)*16*col_per_shards+1;
          int from_right = (topology[n,3]-1)*16*col_per_shards+1;

          int left_matrix_idx = 16*16*(2*n-2)+1;
          int right_matrix_idx = 16*16*(2*n-1)+1;

          if (topology[n,2] > total_sample_size){
            left  =  partials_internal_nodes[topology[n,2]-total_sample_size];
          }
          else{
             left = to_matrix(genotype_tip_partials_r[from_left:(from_left+16*col_per_shards-1)],16,col_per_shards);
          }

          if (topology[n,3] > total_sample_size){
               right = partials_internal_nodes[topology[n,3]-total_sample_size];
          }
          else{
             right = to_matrix(genotype_tip_partials_r[from_right:(from_right+16*col_per_shards-1)],16,col_per_shards);
          }

          {
            matrix[16,col_per_shards] node_partial =
              (to_matrix(p_matrices[left_matrix_idx:(left_matrix_idx+255)],16,16)*left) .*
              (to_matrix(p_matrices[right_matrix_idx:(right_matrix_idx+255)],16,16)*right);

            // Per-site rescaling: divide each column by its max to keep values
            // in [0,1], accumulate the log-scale so the final result is unchanged.
            for (s in 1:col_per_shards) {
              real col_max = max(node_partial[:, s]);
              if (col_max > 0) {
                node_partial[:, s] = node_partial[:, s] / col_max;
                log_scale[s] += log(col_max);
              }
            }
            partials_internal_nodes[topology[n,1]-total_sample_size] = node_partial;
          }
        }

          partials_internal_nodes[total_sample_size] =  one_over_16 *partials_internal_nodes[topology[total_sample_size-1,1]-total_sample_size];


   log_lik_shard = sum(to_row_vector(site_weights_current_shard) .*
                       (log(all_ones * partials_internal_nodes[total_sample_size]) +
                        to_row_vector(log_scale))); 
   
   return [log_lik_shard]';
   //return (to_vector(log(all_ones* partials_internal_nodes[total_sample_size])));
 }

   vector tip_clv(int observed_genotype, real seq_amp_error, real allele_dropout_error){

     vector[16] result= rep_vector(0.0, 16);
     ///*AA*    //*CC*    //*GG*/  /*TT*/    /*AC*/    /*AG*/     /*AT*/    /*CG*/     /*CT*/   /*GT*/       /*CA*/        /*GA*/    /*TA*/     /*GC*/    /*TC*/     /*TG*/
     //"A"= 1,   "C"= 2,  "G"= 3,  "T"= 4, "M"= AC=5, "R"=AG= 6,"W"=AT= 7,"S"=CG= 8,"Y"=CT= 9,"K"= GT=10, "M"= CA=5, "R"= GA=6 "W"=TA=7, "S"=GC= 8, "Y"=TC= 9, "K"=TG= 10
     //1           2         3         4         5         6         7         8          9        10         11            12        13         14          15       16
     real obs_homo_same_homo=1-seq_amp_error+0.5*seq_amp_error*allele_dropout_error;
     real obs_homo_diff_homo=(1.0/6.0)*seq_amp_error*allele_dropout_error;
     real obs_hetero_overlapped_homo=(1.0/3.0)*(1-allele_dropout_error)*seq_amp_error;  // CellPhy: (1-ADO)*eps/3 (row sums to 1)
     real obs_hetero_not_overlapped_homo=0.0;
     
     
     real obs_homo_overlapped_hetero=0.5*allele_dropout_error+(1.0/6.0)*seq_amp_error-(1.0/3.0)* seq_amp_error*allele_dropout_error;
     real obs_homo_not_overlapped_hetero=(1.0/6.0)*seq_amp_error*allele_dropout_error;
     real obs_hetero_overlapped_hetero=(1.0/6.0)*(1-allele_dropout_error)*seq_amp_error;
     real obs_hetero_same_hetero=(1-allele_dropout_error)*(1-seq_amp_error);
     
     real obs_hetero_not_overlapped_hetero =0.0;

     if(observed_genotype<=4 )//homozigous
     {
           result[1:4]= rep_vector(obs_homo_diff_homo, 4);
           result[observed_genotype]=obs_homo_same_homo;
          //fill all with obs_homo_overlapped_hetero
           result[5:16] = rep_vector(obs_homo_overlapped_hetero, 12);
           if (observed_genotype==1){
             result[8] = obs_homo_not_overlapped_hetero;
             result[9] = obs_homo_not_overlapped_hetero;
             result[10] = obs_homo_not_overlapped_hetero;
             result[14] = obs_homo_not_overlapped_hetero;
             result[15] = obs_homo_not_overlapped_hetero;
             result[16] = obs_homo_not_overlapped_hetero;
           }
          else if(observed_genotype==2){
              result[6] = obs_homo_not_overlapped_hetero;
             result[7] = obs_homo_not_overlapped_hetero;
             result[10] = obs_homo_not_overlapped_hetero;
             result[12] = obs_homo_not_overlapped_hetero;
             result[13] = obs_homo_not_overlapped_hetero;
             result[16] = obs_homo_not_overlapped_hetero;
          }
          else if(observed_genotype==3){
              result[5] = obs_homo_not_overlapped_hetero;
             result[7] = obs_homo_not_overlapped_hetero;
             result[9] = obs_homo_not_overlapped_hetero;
             result[11] = obs_homo_not_overlapped_hetero;
             result[13] = obs_homo_not_overlapped_hetero;
             result[15] = obs_homo_not_overlapped_hetero;
            
          }
          else{//observed_genotype==4
              result[5] = obs_homo_not_overlapped_hetero;
             result[6] = obs_homo_not_overlapped_hetero;
             result[8] = obs_homo_not_overlapped_hetero;
             result[11] = obs_homo_not_overlapped_hetero;
             result[12] = obs_homo_not_overlapped_hetero;
             result[14] = obs_homo_not_overlapped_hetero;
            
          }
     }
     else{//heterozigous
       
       result[1:4]= rep_vector(0.0, 4);
       result[observed_genotype]=obs_hetero_same_hetero;
       
       if (observed_genotype==5)
       {
            result[1] = obs_hetero_overlapped_homo;
            result[2] = obs_hetero_overlapped_homo;
            
            result[6] = obs_hetero_overlapped_hetero;
            result[7] = obs_hetero_overlapped_hetero;
            result[14] = obs_hetero_overlapped_hetero;
            result[15] = obs_hetero_overlapped_hetero;
       }
      else if (observed_genotype==6){
            result[1] = obs_hetero_overlapped_homo;
            result[3] = obs_hetero_overlapped_homo;
            
            result[5] = obs_hetero_overlapped_hetero;
            result[7] = obs_hetero_overlapped_hetero;
            result[8] = obs_hetero_overlapped_hetero;
            result[16] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==7){
            result[1] = obs_hetero_overlapped_homo;
            result[4] = obs_hetero_overlapped_homo;
            
            result[5] = obs_hetero_overlapped_hetero;
            result[6] = obs_hetero_overlapped_hetero;
            result[9] = obs_hetero_overlapped_hetero;
            result[10] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==8){
            result[2] = obs_hetero_overlapped_homo;
            result[3] = obs_hetero_overlapped_homo;
            
            result[6] = obs_hetero_overlapped_hetero;
            result[9] = obs_hetero_overlapped_hetero;
            result[11] = obs_hetero_overlapped_hetero;
            result[16] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==9){
            result[2] = obs_hetero_overlapped_homo;
            result[4] = obs_hetero_overlapped_homo;
            
            result[7] = obs_hetero_overlapped_hetero;
            result[8] = obs_hetero_overlapped_hetero;
            result[10] = obs_hetero_overlapped_hetero;
            result[11] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==10){
            result[3] = obs_hetero_overlapped_homo;
            result[4] = obs_hetero_overlapped_homo;
            
            result[7] = obs_hetero_overlapped_hetero;
            result[9] = obs_hetero_overlapped_hetero;
            result[12] = obs_hetero_overlapped_hetero;
            result[14] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==11){
            result[1] = obs_hetero_overlapped_homo;
            result[2] = obs_hetero_overlapped_homo;
            
            result[8] = obs_hetero_overlapped_hetero;
            result[9] = obs_hetero_overlapped_hetero;
            result[12] = obs_hetero_overlapped_hetero;
            result[13] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==12){
            result[1] = obs_hetero_overlapped_homo;
            result[3] = obs_hetero_overlapped_homo;
            
            result[10] = obs_hetero_overlapped_hetero;
            result[11] = obs_hetero_overlapped_hetero;
            result[13] = obs_hetero_overlapped_hetero;
            result[14] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==13){
            result[1] = obs_hetero_overlapped_homo;
            result[4] = obs_hetero_overlapped_homo;
            
            result[11] = obs_hetero_overlapped_hetero;
            result[12] = obs_hetero_overlapped_hetero;
            result[15] = obs_hetero_overlapped_hetero;
            result[16] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==14){
            result[2] = obs_hetero_overlapped_homo;
            result[3] = obs_hetero_overlapped_homo;
            
            result[5] = obs_hetero_overlapped_hetero;
            result[10] = obs_hetero_overlapped_hetero;
            result[12] = obs_hetero_overlapped_hetero;
            result[15] = obs_hetero_overlapped_hetero;
      }
      else if (observed_genotype==15){
            result[2] = obs_hetero_overlapped_homo;
            result[4] = obs_hetero_overlapped_homo;
            
            result[5] = obs_hetero_overlapped_hetero;
            result[13] = obs_hetero_overlapped_hetero;
            result[14] = obs_hetero_overlapped_hetero;
            result[16] = obs_hetero_overlapped_hetero;
      }
      else{//observed_genotype==16
            result[3] = obs_hetero_overlapped_homo;
            result[4] = obs_hetero_overlapped_homo;
            
            result[6] = obs_hetero_overlapped_hetero;
            result[8] = obs_hetero_overlapped_hetero;
            result[13] = obs_hetero_overlapped_hetero;
            result[15] = obs_hetero_overlapped_hetero;
      }
     }

     if (observed_genotype >= 5 && observed_genotype <= 10) {
         result[observed_genotype + 6] = obs_hetero_same_hetero;
     } else if (observed_genotype >= 11 && observed_genotype <= 16) {
         result[observed_genotype - 6] = obs_hetero_same_hetero;
     }
     return(result);
 }
  array[] matrix calculate_gtr_p_matrices_gt16(vector freqs, vector rates, vector blens){
		int bcount = rows(blens);
		array[bcount] matrix[16,16] pmats; // probability matrices

		matrix[16,16] Q; // rate matrix
		matrix[16,16] P2 = diag_matrix(sqrt(freqs));        // diagonal sqrt frequencies
		matrix[16,16] P2inv = diag_matrix(1.0 ./ sqrt(freqs)); // diagonal inverse sqrt frequencies
		matrix[16,16] A; // another symmetric matrix
		vector[16] eigenvalues;
		matrix[16,16] eigenvectors;
		matrix[16,16] m1;
		matrix[16,16] m2;
		real s ;
		int index;
		// symmetric rate matrix
		                  /*AA*//*CC*//*GG*/ /*TT*/   /*AC*/    /*AG*/     /*AT*/  /*CG*/     /*CT*/   /*GT*/    /*CA*/    /*GA*/    /*TA*/     /*GC*/    /*TC*/     /*TG*/
		matrix[16,16] R = [[0.0,  0.0,  0.0,  0.0, rates[1], rates[2], rates[3],     0.0,       0.0,     0.0,  rates[1], rates[2], rates[3],     0.0,       0.0,      0.0],  /* AA */
						           [0.0,  0.0,  0.0,  0.0, rates[1],      0.0,      0.0, rates[4], rates[5],     0.0,  rates[1],      0.0,      0.0, rates[4], rates[5],      0.0],  /* CC */
						           [0.0,  0.0,  0.0,  0.0,      0.0, rates[2],      0.0, rates[4],      0.0, rates[6],      0.0, rates[2],      0.0, rates[4],      0.0, rates[6]],  /* GG */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0, rates[3],      0.0, rates[5], rates[6],      0.0,      0.0, rates[3],      0.0, rates[5], rates[6]],  /* TT */
						           [0.0,  0.0,  0.0,  0.0,      0.0, rates[4], rates[5], rates[2], rates[3],      0.0,      0.0,      0.0,      0.0, rates[2], rates[3],      0.0],  /* AC */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0, rates[6], rates[1],      0.0, rates[3],      0.0,      0.0,      0.0,      0.0,      0.0, rates[3]],  /* AG */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0, rates[1], rates[2],      0.0,      0.0,      0.0,      0.0,      0.0,      0.0],  /* AT */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0, rates[6], rates[5], rates[2],      0.0,      0.0,      0.0,      0.0, rates[5]],  /* CG */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[4], rates[3],      0.0,      0.0,      0.0,      0.0,      0.0],  /* CT */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[3],      0.0, rates[5],      0.0,      0.0],  /* GT */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[4], rates[5],      0.0,      0.0,      0.0],  /* CA */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[6], rates[1],      0.0,      0.0],  /* GA */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[1], rates[2]],  /* TA */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[6],      0.0],  /* GC */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0, rates[4]],  /* TC */
						           [0.0,  0.0,  0.0,  0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0,      0.0]]  /* TG */
						           ;



		R= R+R';
		s = 0.0;
		index = 1;
		Q = R * diag_matrix(freqs);
		for (i in 1:4) {
			Q[i,i] = 0.0;
			Q[i,i] = -sum(Q[i,1:16]);
			s -= Q[i,i] * freqs[i];
		}
		Q /= s;
		A = P2 * Q * P2inv;
		eigenvalues = eigenvalues_sym(A);
		eigenvectors = eigenvectors_sym(A);
		m1 = P2inv * eigenvectors;
		m2 = eigenvectors' * P2;
			for( b in 1:bcount ){
				pmats[index] = m1 * diag_matrix(exp(eigenvalues*blens[b])) * m2;
				index += 1;
			}
		return pmats;
	}
  int count_valid_elements_vector(vector values){
    int count =1;
    int result;
    if (rows(values)==0){
       result=0;
    }
    else{
       while(count>=1 && count<= rows(values) && !is_nan(values[count])){
        count = count +1;
        }
     result = count -1;
     }
    return(result);
  }
  int find_integer(int x, array[] int values){
     int i=1;
     int result= -1;
     while (i <= num_elements(values) && (abs(values[i] -x) >0.00001))
     {
          i=i+1;
     }
     if ((num_elements(values)==0) ||  (i>num_elements(values)))
        result=-1;
      else
         result=i;
      return(result);
  }
  int find(real x, vector values){
     int i=1;
     int result= -1;
     while (i <= rows(values) && (abs(values[i] -x) >0.00001))
     {
          i=i+1;
     }
     if ((rows(values)==0) ||  (i>rows(values)))
        result=-1;
      else
         result=i;
      return(result);
  }
  int find_sorted(real x, vector sorted_values){
     int i=1;
     int result= -1;
     while (i <= rows(sorted_values)  && (abs(sorted_values[i] -x) >0.00001) && sorted_values[i]< x)
     {
          i=i+1;
     }
     if ((rows(sorted_values)==0) ||  (i>rows(sorted_values)) || (i>= 1 && i<=rows(sorted_values) && sorted_values[i]> x) )
        result=-1;
      else
         result=i;
      return(result);
  }
  array[] int cumulative_sum_integer(array[] int values, int N){
       array[N] int result;
       int current_sum=0;
       for(i in 1:N) {
            current_sum+=values[i];
            result[i]=current_sum;
       }
       return(result);
  }
  vector  difference_sorted_lists(vector sorted_list, vector sorted_sublist){
       vector[0] result;
       int idx_list=1;
       int idx_sublist=1;
       while(idx_list <= rows(sorted_list)) {
            if (sorted_list[idx_list]< sorted_sublist[idx_sublist]){
              result =append_row(result,sorted_list[idx_list] );
              idx_list= idx_list+1;
            }
            else if (sorted_list[idx_list]> sorted_sublist[idx_sublist]){
              result =append_row(result,sorted_list[idx_list] );
              idx_sublist= idx_sublist+1;
            }
            else{
              idx_list= idx_list+1;
              idx_sublist= idx_sublist+1;
            }
       }
       return(result);
  }
   int get_index_coal_time_above_MRCA_in_oldest_population_time_less_than(real time_in_oldest_population_time, vector sorted_coal_times_in_oldest_population_time){
    int idx;
    idx=1;
    while(idx <=rows(sorted_coal_times_in_oldest_population_time) && sorted_coal_times_in_oldest_population_time[idx]<time_in_oldest_population_time){
            idx= idx+1;
       }
    return(idx);
  }

  real model_time_to_standard_time(real t,
         real torigin,
         real delta,
         real K)
         {
          real model_time=0.0;
          real a = exp(delta * t) - 1.0;
          real b = 1.0 - exp(-1.0 * delta * torigin);
          real c = 1.0 - exp(-1.0 * delta * (torigin - t));
          real d;
          real numerator;
          real  denominator;
          if (K==0){
            model_time = a * b / (delta * c);
            return(2.0*model_time/ delta);
          }
         else{
           c = exp(-1.0 * delta * torigin);
           d = 1.0 -c;
           a = ((K / delta) * d) - c;
           b = 1.0 - (K/ delta)*d;
           numerator =(a*exp(delta*t)+b);
           denominator = 1-exp(-delta*(torigin-t));
           numerator =(a*exp(delta*t)+b);
           denominator = 1-exp(-delta*(torigin-t));

           model_time = (2.0 / K )*log(numerator/denominator);
           return(model_time);
            }
         }
    real standard_time_to_model_time(real V,
         real torigin,
         real delta,
         real K)
         {
        real a;
        real b;
        real c;
        real d;
        real e;
        real x;
        real firstTerm;
        real secondTerm = 1.0 / delta;
        real thirdTerm;
        real numerator;
        real denominator;
        real StandardTimeG;
        if (K==0){
           a =  exp(-1.0 * delta * torigin);
           b = (1 - a) * (1 - a) * (1.0 / a);
           c = 1 - a;
           d = (1 - a) * (1.0 / a);
           e = V + d;
           thirdTerm = log(1 - b / e);
           thirdTerm = log(1 - ((1 - a) * (1 - a) * (1.0 / a)) / (V * delta + (1 - a) * (1.0 / a)));
           thirdTerm = log(1 + delta * V - a) - log(1 + (delta * V - 1) * a);
            StandardTimeG = secondTerm * thirdTerm;

        if ( (1 + delta * V - a) <= 0 ||   (1 + (delta * V - 1)*a ) <= 0 ) // do approximation if required
        {
            StandardTimeG = 0.0;
            firstTerm = 0.0;
            secondTerm = 0.0;
            thirdTerm = 0.0;
            a = 0.0;
            b = 0.0;
            c = 0.0;
            d = 0.0;
            e = 0.0;
            a = 1 / delta;
            b = log(1 + delta * V);
            firstTerm = a * b;
            d = (V * V * delta * exp(-1.0 * delta * torigin)) / (1 + V);
            secondTerm =  d;
            StandardTimeG = firstTerm - secondTerm;
           }
       }
       else {
          x = exp(K*V /2.0);
          c = exp(-1.0 * delta * torigin);
          d= 1.0 -c;
          a = ((K/delta) * d ) - c;
          b = 1.0 - (K/ delta)*d;
          numerator = x -b;
          denominator = (x*c) +a;
          thirdTerm= log(numerator/denominator);
          StandardTimeG = secondTerm * thirdTerm;
          }
        return StandardTimeG;
         }
      vector  from_model_time_to_Kingman_coalescent_time(vector coal_times_model_time, real torigin,
         real delta,
         real K){

        vector [rows(coal_times_model_time)] result;
        for(i in 1:rows(coal_times_model_time)){
           if ( !is_nan(coal_times_model_time[i]))
               result[i]= model_time_to_standard_time(coal_times_model_time[i], torigin, delta, K );
           else
              result[i]=-1;
        }
        return(result);
      }
  real log_lik_no_coalescent_between_times(real from,  real to, int number_alive_ind, real torigin, real delta, real  K){
    real  result =  0.0;
    real cumulative_to;
    real cumulative_from;
    if (number_alive_ind>1){
      cumulative_to = model_time_to_standard_time(to, torigin, delta, K);
      cumulative_from = model_time_to_standard_time(from, torigin, delta, K);
      result= log(choose(number_alive_ind,2)) -1.0 *choose(number_alive_ind,2)*(cumulative_to-cumulative_from);
    }
    return(result);
  }
  real conditionalDensityTOrigin_rng(real delta, int sample_size){
        real number_ancestors_population_when_sample_minus_one;
        real U;
        real torigin;
        real torigin_in_model_time_oldest_population;
        real term;
        number_ancestors_population_when_sample_minus_one = 2*sample_size;
        U = gamma_rng(number_ancestors_population_when_sample_minus_one+1, 1);
        term = 1.0- delta /(U+delta);
        if (term <= 0){
          reject("term must not be negative; found term=", term);
        }
        else{
            torigin= -(1.0 / delta)*log(term);
        }
        return(torigin);
  }
  real conditionalDensityTOrigin_pdf( real y, real delta,  int sample_size) {
      real result;
      real term1;
      real term2;
      real term3;
      real partial;
      term1 = exp(-1.0*delta*y);
      term2 = delta * term1;
      term3 = 1.0-term1;
      partial = delta * term2 /(term3 * term3);
      partial = partial * exp( -1 * term2/term3);

      result  = partial;
      return(result);
   }
  real conditionalDensityTOrigin_lpdf( real y, real delta,  int sample_size) {
      // log f(T|Delta) = 2 log Delta - Delta T - 2 log(1-e^{-Delta T}) - Delta e^{-Delta T}/(1-e^{-Delta T})
    
      real one_minus_u = -expm1(-delta * y);
      return 2 * log(delta) - delta * y - 2 * log(one_minus_u)
             - delta * exp(-delta * y) / one_minus_u;
   }
  real conditionalDensityTOrigin_CDF(real y, real delta,  int sample_size) {
     real term1;
     real term2;
     real term3;
     real result;
     term1 = exp(-1.0 * delta * y);
     term2 = delta * term1;
     term3 = 1.0-term1;
     result = exp( -1.0 * term2/term3);

     return(result);
  }
    real conditionalDensityTOrigin_LCDF(real y, real delta,  int sample_size) {
     real term1;
     real term2;
     real term3;
     real result;
     term1 = exp(-1.0 * delta * y);
     term2 = delta * term1;
     term3 = 1.0-term1;
     result =  -1.0* term2/term3;
    return(log(result));
 }
  real conditionalDensityTOrigin_LCCDF(real y, real delta,  int sample_size) {
    real term1;
    real term2;
    real term3;
    real result;
    result = conditionalDensityTOrigin_CDF(y, delta, sample_size );
    return(log(1-result));
 }
  real log_h(real t,
         real torigin,
         real delta,
         real K){

    real a = 1.0 - exp(-1.0 * delta * (torigin - t));
    real first_term = 2.0 * log(a);
    real second_term = -1.0 * delta * t;
    real third_term = exp(delta * t);
    real above_term = first_term + second_term;
    real b = 1.0 - exp(-1.0 * delta * torigin);
    real  below_term = 2.0 * log(b);
    real extra_term = log(1+ (K /delta)*b*(third_term -1.0) / a );
    real logH;
    if (K==0)
        logH = above_term - below_term;
    else
        logH =  above_term - below_term + extra_term;
    return(logH);
  }

  real lbd_coalescent_one_pop(vector t_sorted, int n, real K, real delta, real torigin) {
    real ll = 0.0;
    real Lprev = 0.0;
    int m = n;
    for (k in 1:rows(t_sorted)) {
      real Lt = model_time_to_standard_time(t_sorted[k], torigin, delta, K);
      ll += log(2.0) - log_h(t_sorted[k], torigin, delta, K)
            - 0.5 * m * (m - 1) * (Lt - Lprev);
      Lprev = Lt;
      m -= 1;
    }
    return ll;
  }
   real log_likelihood_subpopulation(int order, int sample_size, real K, real delta, real torigin, array[] int positions,
                                     vector sorted_coal_time_with_previous_torigins_in_model_time, vector previous_torigins_in_model_time){

    real log_lik = 0.0;
    real current_time;
    int  alive_cells;
    real term_only_after_first_coal_event;
    real zero =0.0;
    int currentCoalescentEventInThisEpoch=-1;
    vector[rows(sorted_coal_time_with_previous_torigins_in_model_time)+1] padded_coalescent_times =
                                                  append_row(zero, sorted_coal_time_with_previous_torigins_in_model_time);
    real last_event_time_before_migration=0.0;


 

    alive_cells = sample_size;//alive_cells goes from sample_size downto 2
    for(j in 1:rows(padded_coalescent_times)){
      current_time = padded_coalescent_times[j];

      if (abs(current_time - torigin)<0.00000001)
        return log_lik;

      if (current_time < 0.0) continue;//those are not real inmigrants

      if (order > 1 && rows(previous_torigins_in_model_time) > 0 && find(current_time, previous_torigins_in_model_time)!= -1){//= -1

        if (alive_cells >1){
            log_lik+= log_lik_no_coalescent_between_times( last_event_time_before_migration,  current_time,  alive_cells,  torigin,  delta,  K);
            alive_cells= alive_cells+1;
            currentCoalescentEventInThisEpoch=1;
            last_event_time_before_migration= current_time;
            }
      }
      else{
         //alive_cells =(sample_size-j+1);//alive_cells goes from sample_size downto 2
        if (alive_cells >1) {
            log_lik = log_lik + log(alive_cells*(alive_cells-1)/2.0);
            log_lik = log_lik + log(2.0)-log_h(current_time,torigin, delta, K);
            if (abs(current_time)<0.00001){
              term_only_after_first_coal_event=0.0;
            }
            else{
                   term_only_after_first_coal_event= model_time_to_standard_time(last_event_time_before_migration,torigin, delta, K);
              }
             log_lik = log_lik - (alive_cells*(alive_cells-1)/2.0)*(model_time_to_standard_time(current_time,torigin, delta, K)-
                  term_only_after_first_coal_event);
              alive_cells= alive_cells-1;
              currentCoalescentEventInThisEpoch= currentCoalescentEventInThisEpoch+1;
              last_event_time_before_migration= current_time;
            }
         }
      }
      return(log_lik);
    }
    vector structured_coalescent_rng(vector deltas,vector torigins_in_model_time, vector torigins_in_model_time_oldest_population,
                                   vector pop_sizes_proportion, array[] int sample_sizes,  real K ){
    int total_sample_size=sum(sample_sizes);
    int N = rows(deltas);
    int current_pos=1;
    int current_pos_migrations=1;
    int number_inmigrants=1;
    int index_next_immigrants=1;
    int global_index_next_immigrants=1;
    //counting torigin as immigrant
    int  indexes_inmigrants = 1;
    vector[total_sample_size-1] coal_event_times_model_time_oldest_population;

    coal_event_times_model_time_oldest_population=rep_vector(torigins_in_model_time_oldest_population[1]+1,total_sample_size-1);

 
    for(i in 1:num_elements(sample_sizes)){
        int sample_size= sample_sizes[i];
        int current_sample_size= sample_size;
        int index_father_population=0;
        current_pos=1;
        if (i==1){
            vector[sample_size-1] number_ancestors_sample;
            vector[sample_size-1] rate_exp;
            vector[sample_size-1] times;
            //vector[sample_size-1] reverse_times;
            vector[sample_size-1] cum_sum_times;

            for(j in 2:sample_size){
               number_ancestors_sample[j-1]=j;
               rate_exp[j-1]=0.5*j*(j-1);
               times[j-1] = exponential_rng(rate_exp[j-1]);
            }
            //print("times=",times);
            for(j in 1:(sample_size-1)){
              cum_sum_times[j] = sum(times[j:(sample_size-1)]);
              coal_event_times_model_time_oldest_population[ sample_size-j]= standard_time_to_model_time(cum_sum_times[j],
                                                                                                 torigins_in_model_time[i],
                                                                                                 deltas[i],
                                                                                                 K);

            }
      
            coal_event_times_model_time_oldest_population[1:(sample_size-1)] = (pop_sizes_proportion[i]/pop_sizes_proportion[N]) *
                                                     (coal_event_times_model_time_oldest_population[1:(sample_size-1)]);
            coal_event_times_model_time_oldest_population[sample_size]= torigins_in_model_time_oldest_population[i];
            current_pos = sample_size+1;

            index_father_population=2;
        }
    }
    return(coal_event_times_model_time_oldest_population);
  }
  real structured_coalescent_lpdf(vector coal_event_times_model_time_oldest_population, vector deltas, vector torigins_in_model_time,
                              vector sorted_torigins_in_model_time_oldest_population,  vector pop_sizes_proportion, array[] int sample_sizes,  real K){

    real log_lik=0.0;
    int cum_sample_size=0;
    int cum_number_coal=0;
    int first_position_coal_event=1;
    int N= rows(deltas);
    int pos_next_torigin = 0;


    cum_sample_size=0;

    for(i in 1:num_elements(sample_sizes)){
         int order=i;
         int number_events= sample_sizes[i]-1;
         array[sample_sizes[i]] int positions = rep_array(1,sample_sizes[i] );
         vector[number_events] current_coal_event_times_with_immigrants;

         if (i==1){
           current_coal_event_times_with_immigrants[1:number_events] = (coal_event_times_model_time_oldest_population[ 1:number_events]) ;
           log_lik = log_lik + lbd_coalescent_one_pop(current_coal_event_times_with_immigrants,
                                      sample_sizes[i], K, deltas[i], torigins_in_model_time[i]);
         // print("i=1 log_lik=",log_lik );
         }

    }
    return(log_lik);
  }


  int is_in(int pos,array[] int pos_var) {
   
    for (p in 1:(size(pos_var))) {
       if (pos_var[p]==pos) {
 
          return 1;
       } 
    }
    return 0;
  }
}
data{
  real<lower=0.0, upper=2.0> K;//parameter for the model M_K
  int<lower=1> N;//number of populations
  int<lower=2> total_sample_size;
  int <lower=0> L;// alignment length
  array[total_sample_size,L] int<lower=0,upper=16> genotype_tipdata;
  array[L] int<lower=1> site_weights;
  array[total_sample_size-1,3] int<lower=0,upper=2*total_sample_size> topology;
  array[total_sample_size] int<lower=0,upper=total_sample_size> tip_association;

  matrix[2*total_sample_size-2, total_sample_size-1 ] coal_times_to_branch_lengths;
  real<lower=0.0> seq_amp_error;
  real<lower=0.0> allele_dropout_error;
  int<lower=1> n_cores;
  int<lower=0> number_invariant_sites; // Fix Issue 5: added to match R script input_stan list
  // theta_fixed: if > 0, fix theta to this value instead of sampling it.
  // Use theta_fixed=1.0 for validation when true theta is known; 0.0 to estimate.
  real<lower=0.0> theta_fixed;

}
transformed data{
    int number_branches = 2*total_sample_size-2;
    array[2*total_sample_size-1] int number_of_tips_below;
    int remainder = (L) % n_cores;
    int additional_n_cols = (remainder != 0)? n_cores - (L) % n_cores: 0;
    int<lower=0> col_per_shards = (L+additional_n_cols) %/% n_cores ;
    
    array[2*total_sample_size-1] int number_of_coalescent_times_below;
    //array[2*total_sample_size,L] vector[16] genotype_tip_partials;
    int shard_begin = 1;
    real sum_w = sum(to_row_vector(site_weights));
    // FIX: site_weights has length L; the last shard read past it when
    // L % n_cores != 0. Padded columns get weight 0 (their tip partials are 1).
    array[L + additional_n_cols] int site_weights_padded = rep_array(0, L + additional_n_cols);

    array[n_cores, 16*col_per_shards*total_sample_size] real genotype_tip_partials_r;
    array[n_cores, 16*col_per_shards*total_sample_size] int total_sample_size_topology_i;
    array[n_cores] vector[0] empty_array;

    vector[16] e1= rep_vector(0.0,16);
    
    //vector[16*(L+1+additional_n_cols)*2*total_sample_size] genotype_partials;//the last  columns are needed to correct for the ASC

    array[total_sample_size] matrix[16,1] genotype_partials_asc;


    matrix[total_sample_size-1, 2*total_sample_size-1] indexes_nodes_below= rep_matrix(0, total_sample_size-1,2*total_sample_size-1 );
    array[2*total_sample_size-1] int map_internal_node_topology_row= rep_array(0,2*total_sample_size-1);
    //matrix[number_branches, total_sample_size-1 ] coal_times_to_branch_lengths= rep_matrix(0, number_branches, total_sample_size-1);
    vector [3*total_sample_size-4] w;
    array[3*total_sample_size-4] int v;
    array[number_branches+1] int u;

    e1[1]= 1.0;
    site_weights_padded[1:L] = site_weights;
    

    for(i in 1:(total_sample_size)){
       number_of_tips_below[i]=1;
       number_of_coalescent_times_below[i]=0;
    }
      for(i in 1:(total_sample_size-1)){
       number_of_tips_below[topology[i,1]]=number_of_tips_below[topology[i,2]]+ number_of_tips_below[topology[i,3]];
       number_of_coalescent_times_below[topology[i,1]]=number_of_coalescent_times_below[topology[i,2]]+ number_of_coalescent_times_below[topology[i,3]]+1;
       map_internal_node_topology_row[topology[i,1]]=i; 
      
       }
 
    for(i in 1:(total_sample_size-1)){
        int parent_node_idx = topology[i,1];
        int left_node_idx = topology[i,2];
        int right_node_idx = topology[i,3];
        int current_row = i;
        number_of_tips_below[parent_node_idx] = number_of_tips_below[left_node_idx]+ number_of_tips_below[right_node_idx];
        number_of_coalescent_times_below[parent_node_idx] = number_of_coalescent_times_below[left_node_idx]+ number_of_coalescent_times_below[right_node_idx]+1;
    }


    w=csr_extract_w(coal_times_to_branch_lengths);
    v=csr_extract_v(coal_times_to_branch_lengths);
    u=csr_extract_u(coal_times_to_branch_lengths);
  

    for (k in 1:n_cores) {
        
         
         int shard_end = shard_begin + (total_sample_size*col_per_shards*16) -1;
         int begin_tip = 1;
         

         total_sample_size_topology_i[k] = rep_array(1, 16*col_per_shards*total_sample_size);
         total_sample_size_topology_i[k, 1] = total_sample_size;
         total_sample_size_topology_i[k, 2:(total_sample_size)] = topology[1:(total_sample_size-1), 1];
         total_sample_size_topology_i[k, (total_sample_size+1):(2*total_sample_size-1)] = topology[1:(total_sample_size-1), 2];
         total_sample_size_topology_i[k, (2*total_sample_size):(3*total_sample_size-2)] = topology[1:(total_sample_size-1), 3];
         total_sample_size_topology_i[k, 3*total_sample_size-1] = col_per_shards;

         total_sample_size_topology_i[k, (3*total_sample_size):(3*total_sample_size+col_per_shards-1)]= site_weights_padded[((k-1)*col_per_shards+1):(k*col_per_shards)];
         for( n in 1:total_sample_size ) {//rows
          
          int end_tip = begin_tip + 16*col_per_shards -1;
          
          int tip_index = tip_association[n];

          int begin_site = begin_tip;

          

          for( i in ((k-1)*col_per_shards+1):(k*col_per_shards) ) {//columns
               
              int end_site = begin_site  +16 -1 ;

            

              if(i<=L){

                  if (genotype_tipdata[tip_index,i]!= 0){
                  //by columns
                  // genotype_tip_partials[n][1:16, i ] = tip_clv(genotype_tipdata[tip_index,i], seq_amp_error, allele_dropout_error);
                   genotype_tip_partials_r[k, begin_site:end_site ] = to_array_1d(tip_clv(genotype_tipdata[tip_index,i], seq_amp_error, allele_dropout_error));
                  
                  }
                 else{//N genotype
                   //genotype_tip_partials[n][1:16, i ]  = rep_vector(1.0, 16);
                   genotype_tip_partials_r[k, begin_site:end_site  ]  = rep_array(1.0, 16);
                 }   

              }
  
              else{//i>(L+1)


                 genotype_tip_partials_r[k, begin_site:end_site ] = rep_array(1.0, 16);

              }   
              begin_site += 16;

          }

          begin_tip += 16*col_per_shards;
      }

      shard_begin += (total_sample_size*col_per_shards*16);

    }
   
    


    for( n in 1:total_sample_size ) {//rows
          genotype_partials_asc[n]= to_matrix(tip_clv(1, seq_amp_error, allele_dropout_error));
      }

      for (i in 1:(total_sample_size-1)){

            map_internal_node_topology_row[topology[i,1]]=i;
            if (topology[i,2] > total_sample_size){
              indexes_nodes_below[i,]= indexes_nodes_below[map_internal_node_topology_row[topology[i,2]],];
            }
           if (topology[i,3] > total_sample_size){
                 indexes_nodes_below[i,]= indexes_nodes_below[i,] + indexes_nodes_below[map_internal_node_topology_row[topology[i,3]],];

           }
           indexes_nodes_below[i,topology[i,1]]=1;
      }

}
// =============================================================================
// STICK-BREAKING / DIRICHLET SIMPLEX PARAMETRIZATION FOR COALESCENT TIMES
// =============================================================================
// Represent the n inter-coalescent intervals (including the final interval from
// t_{n-1} to T) as fractions of T via a Dirichlet prior:
//
//   coal_fracs[1..n] ~ Dirichlet(1, ..., 1)   (uniform on simplex)
//   t_k = T × Σ_{j=1}^{k} coal_fracs[j]       for k = 1..n-1
//
// Properties:
//   • Automatically 0 < t_1 < t_2 < ... < t_{n-1} < T  (no explicit constraint)
//   • Stan's internal stick-breaking representation is numerically stable
//   • No overflow, no bounded-parameter boundary issues
//   • Dirichlet(1) = uniform prior on simplex (non-informative)
//
// Jacobian: t_k = T × Σ_{j≤k} fracs[j], so dt/d(fracs, T) has det = T^{n-1}
//   → target += (n-1) × log(T)  
//   Stan automatically handles the Dirichlet / stick-breaking Jacobian.
// =============================================================================
parameters{

  real<lower=0.01> gamma;
  real<lower=0.0>  torigins_in_model_time_oldest_population;
  real<lower=0.0>  theta;


  simplex[total_sample_size] coal_fracs;
}

transformed parameters {
 
  positive_ordered[total_sample_size-1] coal_event_times_model_time_oldest_population;
  real<lower=0.0> theta_eff = (theta_fixed > 0.0) ? theta_fixed : theta;
  coal_event_times_model_time_oldest_population =
      head(cumulative_sum(coal_fracs), total_sample_size-1) *
      torigins_in_model_time_oldest_population;
}
model{
  real b;
  real a;
  real c;
  real exp_2_3;
  real exp_4_3;
  real a_divide_by_3;
  real asc_correction;
  real log_lik_constant_site;
  real one_over_16 = 1.0/16.0;

  matrix[16,1] left;
  matrix[16,1] right;
  array[total_sample_size] matrix[16,1] genotype_internal_partials_asc; //the last  column are needed to correct for the ASC


  vector[16*16*number_branches] p_matrices_vector; // finite-time transition matrices for each branch
  array[number_branches] matrix[16,16] p_matrices; // finite-time transition matrices for each branch
  vector[number_branches] branch_lengths;
 
  vector[number_branches] J_diag_theta;
  row_vector[16] all_ones = to_row_vector(rep_vector(1, 16));
  row_vector[16] all_one_over_16 = to_row_vector(rep_vector(one_over_16, 16));
  vector[n_cores] log_lik_per_shard;

  gamma ~ exponential(0.05);


  theta ~ exponential(1);
  torigins_in_model_time_oldest_population~conditionalDensityTOrigin(gamma, total_sample_size);

  target += (total_sample_size - 1) * log(torigins_in_model_time_oldest_population);

  coal_event_times_model_time_oldest_population~structured_coalescent([gamma]', [torigins_in_model_time_oldest_population]',
                    [torigins_in_model_time_oldest_population]',
                    [1.0]', {total_sample_size}, K);

  branch_lengths = csr_matrix_times_vector(number_branches, total_sample_size-1, w, v, u, coal_event_times_model_time_oldest_population);



 for( k in 1:number_branches){
      int begin_matrix_idx = 16*16*(k-1)+1;
      int end_matrix_idx = 16*16*k;

      exp_4_3 = exp(-4.0*branch_lengths[k]*theta_eff/3.0);
      exp_2_3 = exp(-2.0*branch_lengths[k]*theta_eff/3.0);
      b = (1.0/16.0)*(1 - exp_2_3)*(1 - exp_2_3);  // GTJC16: (1-eps)^2/16, eps = exp(-2 t theta/3)
      
      p_matrices_vector[begin_matrix_idx:end_matrix_idx ] = rep_vector(b, 256);

      c = (1.0/16.0)*(1-3*exp_4_3+2*exp_2_3);

      
     for(i in 1:16){
          
          int begin_col_idx = begin_matrix_idx+16*(i-1);

          if(i==1){
            //rows 5, 6, 7, 11, 12, 13
             p_matrices_vector[begin_col_idx+4]= c;
             p_matrices_vector[begin_col_idx+5]= c;
             p_matrices_vector[begin_col_idx+6]= c;
             p_matrices_vector[begin_col_idx+10]= c;
             p_matrices_vector[begin_col_idx+11]= c;
             p_matrices_vector[begin_col_idx+12]= c;

          }
          else if(i==2){
           //rows 5, 8, 9, 11, 14, 15
             p_matrices_vector[begin_col_idx+4]= c;
             p_matrices_vector[begin_col_idx+7]= c;
             p_matrices_vector[begin_col_idx+8]= c;
             p_matrices_vector[begin_col_idx+10]= c;
             p_matrices_vector[begin_col_idx+13]= c;
             p_matrices_vector[begin_col_idx+14]= c;
          }
          else if(i==3){
            //rows 6, 8, 10, 12, 14, 16
             p_matrices_vector[begin_col_idx+5]= c;
             p_matrices_vector[begin_col_idx+7]= c;
             p_matrices_vector[begin_col_idx+9]= c;
             p_matrices_vector[begin_col_idx+11]= c;
             p_matrices_vector[begin_col_idx+13]= c;
             p_matrices_vector[begin_col_idx+15]= c;
          }
          else if(i==4){
            //rows 7, 9, 10, 13, 15, 16
             p_matrices_vector[begin_col_idx+6]= c;
             p_matrices_vector[begin_col_idx+8]= c;
             p_matrices_vector[begin_col_idx+9]= c;
             p_matrices_vector[begin_col_idx+12]= c;
             p_matrices_vector[begin_col_idx+14]= c;
             p_matrices_vector[begin_col_idx+15]= c;
    
            
          }
          else if(i==5){
              //rows 1, 2, 6, 7, 14, 15
             p_matrices_vector[begin_col_idx+0]= c;
             p_matrices_vector[begin_col_idx+1]= c;
             p_matrices_vector[begin_col_idx+5]= c;
             p_matrices_vector[begin_col_idx+6]= c;
             p_matrices_vector[begin_col_idx+13]= c;
             p_matrices_vector[begin_col_idx+14]= c;
      
            
          }
          else if(i==6){
               //rows 1, 3, 5, 7, 8, 16
             p_matrices_vector[begin_col_idx+0]= c;
             p_matrices_vector[begin_col_idx+2]= c;
             p_matrices_vector[begin_col_idx+4]= c;
             p_matrices_vector[begin_col_idx+6]= c;
             p_matrices_vector[begin_col_idx+7]= c;
             p_matrices_vector[begin_col_idx+15]= c;
  
            
          }
          else if(i==7){
             //rows 1, 4, 5, 6, 9, 10
             p_matrices_vector[begin_col_idx+0]= c;
             p_matrices_vector[begin_col_idx+3]= c;
             p_matrices_vector[begin_col_idx+4]= c;
             p_matrices_vector[begin_col_idx+5]= c;
             p_matrices_vector[begin_col_idx+8]= c;
             p_matrices_vector[begin_col_idx+9]= c;

            
          }
          else if(i==8){
            //rows 2, 3, 6, 9, 11, 16
             p_matrices_vector[begin_col_idx+1]= c;
             p_matrices_vector[begin_col_idx+2]= c;
             p_matrices_vector[begin_col_idx+5]= c;
             p_matrices_vector[begin_col_idx+8]= c;
             p_matrices_vector[begin_col_idx+10]= c;
             p_matrices_vector[begin_col_idx+15]= c;
          
            
          }
          else if(i==9){
            //rows 2, 4, 7, 8, 10, 11
             p_matrices_vector[begin_col_idx+1]= c;
             p_matrices_vector[begin_col_idx+3]= c;
             p_matrices_vector[begin_col_idx+6]= c;
             p_matrices_vector[begin_col_idx+7]= c;
             p_matrices_vector[begin_col_idx+9]= c;
             p_matrices_vector[begin_col_idx+10]= c;
    
            
          }
          else if(i==10){
            //rows 3, 4, 7, 9, 12, 14
             p_matrices_vector[begin_col_idx+2]= c;
             p_matrices_vector[begin_col_idx+3]= c;
             p_matrices_vector[begin_col_idx+6]= c;
             p_matrices_vector[begin_col_idx+8]= c;
             p_matrices_vector[begin_col_idx+11]= c;
             p_matrices_vector[begin_col_idx+13]= c;
            
          }
          else if(i==11){
            //rows 1, 2, 8, 9, 12, 13
             p_matrices_vector[begin_col_idx+0]= c;
             p_matrices_vector[begin_col_idx+1]= c;
             p_matrices_vector[begin_col_idx+7]= c;
             p_matrices_vector[begin_col_idx+8]= c;
             p_matrices_vector[begin_col_idx+11]= c;
             p_matrices_vector[begin_col_idx+12]= c;
          
            
          }
          else if(i==12){
            //rows 1, 3, 10, 11, 13, 14
             p_matrices_vector[begin_col_idx+0]= c;
             p_matrices_vector[begin_col_idx+2]= c;
             p_matrices_vector[begin_col_idx+9]= c;
             p_matrices_vector[begin_col_idx+10]= c;
             p_matrices_vector[begin_col_idx+12]= c;
             p_matrices_vector[begin_col_idx+13]= c;
      
            
          }
          else if(i==13){
            //rows 1, 4, 11, 12, 15, 16
             p_matrices_vector[begin_col_idx+0]= c;
             p_matrices_vector[begin_col_idx+3]= c;
             p_matrices_vector[begin_col_idx+10]= c;
             p_matrices_vector[begin_col_idx+11]= c;
             p_matrices_vector[begin_col_idx+14]= c;
             p_matrices_vector[begin_col_idx+15]= c;
            
          }
          else if(i==14){
            //rows 2, 3, 5, 10, 12, 15
             p_matrices_vector[begin_col_idx+1]= c;
             p_matrices_vector[begin_col_idx+2]= c;
             p_matrices_vector[begin_col_idx+4]= c;
             p_matrices_vector[begin_col_idx+9]= c;
             p_matrices_vector[begin_col_idx+11]= c;
             p_matrices_vector[begin_col_idx+14]= c;
            
          }
          else if(i==15){
            //rows 2, 4, 5, 13, 14, 16
             p_matrices_vector[begin_col_idx+1]= c;
             p_matrices_vector[begin_col_idx+3]= c;
             p_matrices_vector[begin_col_idx+4]= c;
             p_matrices_vector[begin_col_idx+12]= c;
             p_matrices_vector[begin_col_idx+13]= c;
             p_matrices_vector[begin_col_idx+15]= c;
    
            
          }
          else{//i==16
            //rows 3, 4, 6, 8, 13, 15
             p_matrices_vector[begin_col_idx+2]= c;
             p_matrices_vector[begin_col_idx+3]= c;
             p_matrices_vector[begin_col_idx+5]= c;
             p_matrices_vector[begin_col_idx+7]= c;
             p_matrices_vector[begin_col_idx+12]= c;
             p_matrices_vector[begin_col_idx+14]= c;
          
          }
          
        p_matrices_vector[begin_col_idx+i-1] = (1.0/16.0)*(1 + 3*exp_2_3)*(1 + 3*exp_2_3);  // (1+3 eps)^2/16
        p_matrices[k] = to_matrix(p_matrices_vector[begin_matrix_idx:end_matrix_idx],16,16);
      }
    }

    
  log_lik_per_shard = map_rect(felsenstein_block, p_matrices_vector, empty_array, genotype_tip_partials_r, total_sample_size_topology_i);
    
    
	for( n in 1:(total_sample_size-1) ) {//rows

           left  = (topology[n,2] > total_sample_size)? genotype_internal_partials_asc[topology[n,2]-total_sample_size] :  genotype_partials_asc[topology[n,2]];
           right = (topology[n,3] > total_sample_size)? genotype_internal_partials_asc[topology[n,3]-total_sample_size] :  genotype_partials_asc[topology[n,3]];
          
           genotype_internal_partials_asc[topology[n,1]-total_sample_size] = (p_matrices[2*n-1]*left) .* (p_matrices[2*n]*right);
    }
       
  genotype_internal_partials_asc[total_sample_size] =  one_over_16 *genotype_internal_partials_asc[topology[total_sample_size-1,1]-total_sample_size];
  
  log_lik_constant_site = sum(log(all_ones*genotype_internal_partials_asc[total_sample_size]));

  // Full-likelihood ASC correction for variable-only input:
  //   log L_full = log L_variable + n_invariant × log P(constant site)

  //
  // Reference: Felsenstein (1992), Lewis (2001), Leaché et al. (2015)
  if (number_invariant_sites == 0) {
    asc_correction = 0.0;   // all sites passed: no correction needed
  } else {
    asc_correction = number_invariant_sites * log_lik_constant_site;
  }
  target += sum(log_lik_per_shard) + asc_correction;
}
