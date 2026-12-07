import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import org.deidentifier.arx.*;
import org.deidentifier.arx.criteria.*;
import org.deidentifier.arx.metric.Metric;

public class Anonymize {
    static final String[] QI={"age","sex","race","marital_status","education","native_country"};
    static final String[] FIELDS={"age","sex","race","marital_status","education","native_country","occupation","hours_per_week","income"};
    static final java.nio.charset.Charset UTF8=StandardCharsets.UTF_8;
    static void row(BufferedWriter w,String... values) throws IOException {
        for(int i=0;i<values.length;i++) {if(i>0) w.write(','); w.write('"'); w.write(values[i].replace("\"","\"\"")); w.write('"');} w.newLine();
    }
    public static void main(String[] args) throws Exception {
        Path root=Paths.get(args[0]);
        try(BufferedWriter stats=Files.newBufferedWriter(root.resolve("results/arx_runs.csv"),UTF8)) {
            row(stats,"release","k","distinct_l","input_rows","retained_rows","suppressed_rows","suppression_limit","global_optimum_found","runtime_ms","age_level","sex_level","race_level","marital_status_level","education_level","native_country_level");
            for(int run=0;run<5;run++) {
                int k=new int[]{2,5,10,25,10}[run], l=run==4?2:0;
                String name="adult_k"+k+(l>0?"_l"+l:"");
                Data data=Data.create(root.resolve("private_evaluation/adult_cleaned_with_ids.csv").toFile(),UTF8,',');
                for(String q:QI) data.getDefinition().setAttributeType(q,AttributeType.Hierarchy.create(root.resolve("hierarchies/"+q+".csv").toFile(),UTF8,','));
                data.getDefinition().setAttributeType("occupation",AttributeType.INSENSITIVE_ATTRIBUTE);
                data.getDefinition().setAttributeType("hours_per_week",AttributeType.INSENSITIVE_ATTRIBUTE);
                data.getDefinition().setAttributeType("record_id",AttributeType.INSENSITIVE_ATTRIBUTE);
                data.getDefinition().setAttributeType("income",l>0?AttributeType.SENSITIVE_ATTRIBUTE:AttributeType.INSENSITIVE_ATTRIBUTE);
                ARXConfiguration config=ARXConfiguration.create(0.05,Metric.createLossMetric());
                config.addPrivacyModel(new KAnonymity(k));
                if(l>0) config.addPrivacyModel(new DistinctLDiversity("income",l));
                ARXResult result=new ARXAnonymizer().anonymize(data,config);
                if(!result.isResultAvailable()) throw new IllegalStateException("No feasible transformation for "+name);
                DataHandle h=result.getOutput();
                List<Integer> retained=new ArrayList<>(); int suppressed=0;
                for(int i=0;i<h.getNumRows();i++) { if(h.isOutlier(i)) suppressed++; else retained.add(i); }
                // Shuffle each release independently so source order is not exposed.
                Collections.shuffle(retained,new Random(6550L+run));
                try(BufferedWriter out=Files.newBufferedWriter(root.resolve("anonymized/"+name+".csv"),UTF8);
                    BufferedWriter map=Files.newBufferedWriter(root.resolve("private_evaluation/"+name+"_mapping.csv"),UTF8)) {
                    row(out,FIELDS); row(map,"release_row","record_id");
                    int idx=0;
                    for(int i:retained) {
                        String[] values=new String[FIELDS.length];
                        for(int j=0;j<FIELDS.length;j++) values[j]=h.getValue(i,h.getColumnIndexOf(FIELDS[j]));
                        row(out,values);
                        row(map,Integer.toString(idx++),h.getValue(i,h.getColumnIndexOf("record_id")));
                    }
                }
                String[] s=new String[15]; String[] base={name,""+k,""+l,""+h.getNumRows(),""+retained.size(),""+suppressed,"0.05",""+result.getOptimumFound(),""+result.getTime()};
                System.arraycopy(base,0,s,0,base.length);
                for(int j=0;j<QI.length;j++) s[9+j]=""+result.getGlobalOptimum().getGeneralization(QI[j]);
                row(stats,s); stats.flush(); System.out.println(Arrays.toString(s)); h.release();
            }
        }
    }
}
